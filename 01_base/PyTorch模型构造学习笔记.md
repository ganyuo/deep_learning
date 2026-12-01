---
title: 'PyTorch深度学习-模型构造与参数管理'
published: 2026-12-01 11:17:00
category: 学习笔记
tags: [学习笔记,深度学习,PyTorch]
description: 记录 PyTorch 里怎么搭一个模型：从继承 nn.Module 写自定义模型类，到读取、统计、初始化参数，再到用 state_dict 保存权重、用 torch.export 导出计算图。文中代码都跑过，输出是实际结果。
author: ganyuo
pinned: false
draft: false
comment: true
---

> 本机环境：Miniconda 24.9.2 + 虚拟环境 `python39`（Python 3.9.20）+ `torch 2.8.0+cu128`（实际在 CPU 上运行）
> 参考主线：《动手学深度学习》(d2l) 第 5.1 节「层和块」

前面已经会了张量运算和自动求导，但那时候的网络是用「手写参数 + 手写前向」拼出来的。真实项目里网络动辄几十层，参数上千个，必须有一种**结构化的方式**来描述网络、收集参数、切换训练状态、保存权重。PyTorch 给出的答案就是 `torch.nn.Module`——所有模型、层、损失函数的基类。

| 章节 | 内容 |
| --- | --- |
| 一、自定义模型类 | 继承 `nn.Module`、`__init__` / `forward`、参数登记机制、容器类 |
| 二、读取与初始化参数 | `parameters` / `named_parameters` / `state_dict`、`nn.init`、`apply()`、冻结参数 |
| 三、保存与加载 | 张量、`state_dict`、训练检查点、`torch.export` 导出计算图 |
| 四、常见坑 | 踩过的错误信息与原因 |
| 五、小结 | API 速查与整体脉络 |

---

# 一、自定义模型类

## 1.1 为什么要有 `nn.Module`

如果完全手写，一个两层网络大致长这样：

```python
import torch

# 手写版本：参数是裸张量，靠一个列表管理
W1 = torch.randn(20, 256, requires_grad=True)
b1 = torch.zeros(256, requires_grad=True)
W2 = torch.randn(256, 10, requires_grad=True)
b2 = torch.zeros(10, requires_grad=True)
params = [W1, b1, W2, b2]

# 前向要自己写，还要自己维护这个列表
h = torch.relu(x @ W1 + b1)
out = h @ W2 + b2
```

能跑，但问题很直接：

- 参数和计算逻辑是分离的，加一层就要同时改两处；
- 想让所有参数一起 `.to("cuda")`、一起清零梯度、一起进优化器，得自己写循环；
- 保存时只能自己拼字典，还得保证 key 和变量名对得上；
- 没法嵌套（残差块里再套卷积块），没法复用。

`nn.Module` 把这些事都接管了。它本质上是一个**树形容器**：往 `self` 上挂的所有 `nn.Module` 子对象和 `nn.Parameter`，会被自动登记进这棵树，之后 `parameters()`、`state_dict()`、`.to(device)`、`train()/eval()` 全都能递归地处理整棵树。

## 1.2 最小可用的模型模板

```python
import torch
import torch.nn as nn


class MyModel(nn.Module):
    def __init__(self):
        # 必须先调用父类构造函数，否则后面挂子模块会报错
        super().__init__()
        # 在 __init__ 里声明「有哪些层」，层名会成为参数名的前缀
        self.hidden = nn.Linear(20, 256)   # 输入 20 维，输出 256 维
        self.output = nn.Linear(256, 10)   # 256 维压到 10 维

    def forward(self, x):
        # 定义「数据怎么流」，这里只写张量运算，不碰参数
        x = self.hidden(x)
        x = torch.relu(x)
        return self.output(x)


model = MyModel()
print(model)
```

打印出来是一棵带层级的树，PyTorch 会自动生成这段描述：

```text
MyModel(
  (hidden): Linear(in_features=20, out_features=256, bias=True)
  (output): Linear(in_features=256, out_features=10, bias=True)
)
```

跑一次前向：

```python
x = torch.randn(5, 20)      # 5 个样本，每个 20 维
y = model(x)
print(y.shape)              # torch.Size([5, 10])
```

两个约定必须记住：

1. **`__init__` 里只声明层，`forward` 里只写计算。** 不要在 `forward` 里创建 `nn.Linear`——那样每前向一次就新建一组参数，优化器根本管不到它。
2. **调用时写 `model(x)`，不要写 `model.forward(x)`。** `nn.Module.__call__` 里做了额外的事：执行 forward 钩子（forward hook）、处理 `__call__` 上的 hook 注册、兼容 `torch.compile` 的包装。绕过 `__call__` 会丢掉这些能力。

## 1.3 `nn.Module` 在背后登记了什么

`self.hidden = nn.Linear(20, 256)` 这一句，`nn.Module.__setattr__` 被重写，做了三件事：

1. 发现值是一个 `nn.Module`，把它放进 `self._modules` 字典；
2. 发现值是 `nn.Parameter`，放进 `self._parameters`；
3. 普通属性（int、str、张量）就正常塞进 `__dict__`。

因此 `self.hidden` 这个名字同时充当了**属性名**和**参数名前缀**。可以验证：

```python
print(dict(model.named_children()))
# {'hidden': Linear(...), 'output': Linear(...)}

print([type(m).__name__ for m in model.modules()])
# ['MyModel', 'Linear', 'Linear']，modules() 是深度优先，包含自己
```

注意 `modules()` 会把模型自己也算进去，`children()` 只给直接子层。

反过来说，**只有被登记过的对象才会被管理**。下面这种写法是典型的陷阱：

```python
class BadModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Python 原生 list，不是 nn.Module 也不是 nn.Parameter
        self.layers = [nn.Linear(8, 8) for _ in range(3)]

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


bad = BadModel()
print(len(list(bad.parameters())))   # 0！参数完全没被登记
```

用原生 list 存层，参数一个都不会出现在 `parameters()` 里，优化器拿到的是空列表，训练时「loss 不降、参数不变」。正确写法见 1.5 的 `nn.ModuleList`。

## 1.4 `nn.Parameter` 与 `register_buffer`

`nn.Linear` 之类现成的层内部已经用 `nn.Parameter` 包好了权重，所以 `model.hidden.weight` 是个带 `requires_grad=True` 的 `Parameter`。自己写层时也要这样包：

```python
class ScaleLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # nn.Parameter 让张量变成「可训练参数」：requires_grad 默认 True，且会被登记
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return x * self.gamma + self.beta


layer = ScaleLayer(4)
print(layer.gamma.shape, layer.gamma.requires_grad)   # torch.Size([4]) True
```

如果直接写 `self.gamma = torch.ones(dim)`，它就只是一个普通属性：不会进 `parameters()`，`.to(device)` 时也不会跟着搬走。

还有一类状态**不该训练，但需要跟着模型走**，比如 BatchNorm 的滑动均值、位置编码表、mask。用 `register_buffer`：

```python
class WithMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        # persistent=True（默认）会写进 state_dict；False 则只在内存里
        self.register_buffer("mask", torch.triu(torch.ones(4, 4)))
        self.register_buffer("step", torch.zeros((), dtype=torch.long), persistent=False)

    def forward(self, x):
        return self.proj(x) * self.mask


wm = WithMask()
print(list(dict(wm.named_parameters()).keys()))   # ['proj.weight', 'proj.bias']
print(list(dict(wm.named_buffers()).keys()))      # ['mask']
print(list(wm.state_dict().keys()))               # ['proj.weight', 'proj.bias', 'mask']，step 不在里面
```

三者的区别可以归纳成一张表：

| 类型 | 是否参与求导 | 是否进 `state_dict` | 是否随 `.to()` 迁移 | 典型用途 |
| --- | --- | --- | --- | --- |
| `nn.Parameter` | 是 | 是 | 是 | 权重、偏置 |
| `register_buffer` | 否 | 默认是 | 是 | 滑动均值、mask、位置编码 |
| 普通属性 | 否 | 否 | 否 | 超参、层引用（非 Module 时需注意） |

## 1.5 容器：`Sequential`、`ModuleList`、`ModuleDict`

重复结构用容器写，比一层层起名字清爽。

**`nn.Sequential`**：适合「严格的线性堆叠」，没有分支、没有跨层连接。

```python
net = nn.Sequential(
    nn.Linear(20, 256),
    nn.ReLU(),
    nn.Linear(256, 10),
)
print(net)
# Sequential(
#   (0): Linear(in_features=20, out_features=256, bias=True)
#   (1): ReLU()
#   (2): Linear(in_features=256, out_features=10, bias=True)
# )
```

层名自动变成序号 `0`、`1`、`2`，所以参数名是 `0.weight`、`2.bias` 这种。后续保存/加载要依赖这些名字，所以**层数一变，旧权重就对不上**。可以用 `nn.Sequential(OrderedDict([("fc1", ...), ("act", ...)]))` 起有意义的名字。

**`nn.ModuleList`**：就是个「会登记参数的 list」，本身没有 `forward`，需要自己写循环。构建深层网络时最常用：

```python
class DeepMLP(nn.Module):
    def __init__(self, in_dim, hidden, n_layers):
        super().__init__()
        sizes = [in_dim] + [hidden] * n_layers + [10]
        # ModuleList 会把每个 Linear 登记进参数树
        self.linears = nn.ModuleList(
            nn.Linear(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)
        )

    def forward(self, x):
        for i, lin in enumerate(self.linears):
            x = lin(x)
            if i < len(self.linears) - 1:
                x = torch.relu(x)
        return x


deep = DeepMLP(20, 64, 3)
print(sum(p.numel() for p in deep.parameters()))   # 参数确实被统计到了
print([k for k, _ in deep.named_parameters()][:4])
# ['linears.0.weight', 'linears.0.bias', 'linears.1.weight', 'linears.1.bias']
```

索引 0 到 n 的层名很有规律，但 `ModuleList` 的 `forward` 需要自己实现——想加 skip connection、想共享中间层都得在 `forward` 里写清楚。

**`nn.ModuleDict`**：按字符串键管理子模块，适合「按名字选分支」的结构，比如多个预测头。

```python
class MultiHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(20, 64)
        self.heads = nn.ModuleDict({
            "cls": nn.Linear(64, 10),
            "reg": nn.Linear(64, 1),
        })

    def forward(self, x, task="cls"):
        return self.heads[task](torch.relu(self.backbone(x)))
```

## 1.6 参数共享与嵌套复用

同一个层对象挂到两个属性上，参数只算一份：

```python
class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.Linear(4, 4)
        self.a = layer
        self.b = layer        # 同一个对象，不是拷贝

    def forward(self, x):
        return self.b(self.a(x))


s = Shared()
# 只有 a.weight / a.bias，没有 b.weight：named_parameters 默认去重
print([k for k, _ in s.named_parameters()])   # ['a.weight', 'a.bias']
print(sum(p.numel() for p in s.parameters())) # 20，而不是 40
```

`named_parameters()` 有个 `remove_duplicate=True` 的默认参数，会把重复的（同一 `Parameter` 对象）只保留第一次出现的名字。正因如此，**从 `state_dict` 加载时也必须用同一套共享方式**，否则 `b.weight` 会被判成 unexpected key，一加载就报错。

嵌套复用则是把层当成积木组起来：

```python
class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(x)))   # 残差连接


class ResNetish(nn.Module):
    def __init__(self, dim, n_blocks):
        super().__init__()
        self.stem = nn.Linear(20, dim)
        self.blocks = nn.Sequential(*[Block(dim) for _ in range(n_blocks)])
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))
```

参数名会随层级自动拼接，形如 `blocks.0.fc1.weight`。这种「名字 = 属性路径」的规则，是后面保存/加载能对齐的根本原因。

## 1.7 `forward` 里不要做的事

- **不要创建新参数**：`nn.Linear`、`nn.Parameter` 一律放 `__init__`。
- **不要用 in-place 操作改需要求导的张量**：`x += 1`、`x.relu_()` 在反传时可能报「one of the variables needed for gradient computation has been modified by an inplace operation」。
- **不要假定 batch 维一定存在**：设计时想清楚是否支持 `(B, ...)` 还是 `(...)`，否则导出计算图时形状约束会很麻烦。
- **需要区分的训练/推理行为**（Dropout、BatchNorm）用 `self.training` 判断，或用 `model.train()` / `model.eval()` 统一切换——这两个方法会递归设置所有子模块的 `training` 标志。

---

# 二、读取与初始化模型参数

## 2.1 四种遍历方式，各有各的用途

```python
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.output = nn.Linear(256, 10)

    def forward(self, x):
        return self.output(torch.relu(self.hidden(x)))


model = MyModel()

# 1. 只要参数对象，不要名字：给优化器用
model.parameters()

# 2. 带名字的迭代器：调试、选择性初始化、冻结用
list(model.named_parameters())

# 3. 只取某一层的参数：直接点属性
model.hidden.weight, model.hidden.bias

# 4. 状态字典：保存/加载用，name -> tensor
model.state_dict()
```

实际输出：

```text
named_parameters:
[('hidden.weight', (256, 20)), ('hidden.bias', (256,)),
 ('output.weight', (10, 256)), ('output.bias', (10,))]
state_dict keys: ['hidden.weight', 'hidden.bias', 'output.weight', 'output.bias']
parameter count: 7946
```

手工核对一下这 7946 个参数：

```text
hidden.weight  256 × 20 = 5120
hidden.bias    256
output.weight  10 × 256 = 2560
output.bias    10
合计           7946
```

`state_dict()` 的几个特点值得单独说：

- 它返回的是 `OrderedDict[str, Tensor]`，映射到 `Parameter` **本身**（不是拷贝），所以是浅引用；
- 除了参数，还会包含 `persistent=True` 的 buffer（如 BatchNorm 的 `running_mean`）；
- 它是「纯字典」，跟模型类的代码解耦，这正是它适合做存储格式的原因。

要深拷贝一份用于对比或回滚：

```python
import copy
backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
```

`named_parameters()` 有个容易忽略的行为：**默认只递归、且会去重**。如果只想看某一层的直接参数（不含子层），用：

```python
list(model.hidden.named_parameters())            # 只有 hidden 自己的
list(model.named_modules())                      # 所有子模块（含自己）
list(model.named_children())                     # 只有直接子层
```

## 2.2 参数初始化：为什么重要、由谁负责

`nn.Linear` 在 `reset_parameters()` 里已经做了一次默认初始化：权重是 $\mathcal{U}(-\sqrt{k}, \sqrt{k})$，$k = 1/\text{fan\_in}$；偏置是 $\mathcal{U}(-\sqrt{k}, \sqrt{k})$，其中 $\text{fan\_in}$ 是输入维度。

这只能保证「一开始不全为 0、尺度大致合理」。但网络一深，各层激活值的方差会逐层漂移——初始化太小信号衰减成 0，太大则指数爆炸。所以常见做法是**按层类型显式初始化**。常用函数：

| 函数 | 分布 / 效果 | 适用场景 |
| --- | --- | --- |
| `nn.init.normal_(t, mean, std)` | 正态分布 | 通用，需手调 std |
| `nn.init.uniform_(t, a, b)` | 均匀分布 | 通用 |
| `nn.init.constant_(t, val)` | 常数 | 偏置清零、特殊掩码 |
| `nn.init.zeros_` / `ones_` | 全 0 / 全 1 | 偏置、门控偏置 |
| `nn.init.xavier_uniform_` | $a=\sqrt{6/(\text{fan\_in}+\text{fan\_out})}$ | 配合 tanh、sigmoid |
| `nn.init.xavier_normal_` | 正态，std $=\sqrt{2/(\text{fan\_in}+\text{fan\_out})}$ | 同上，梯度更平滑 |
| `nn.init.kaiming_uniform_` | 保持方差（默认 fan_in + leaky_relu） | 配合 ReLU 系列 |
| `nn.init.kaiming_normal_` | 同上，正态版 | 常用默认选择 |
| `nn.init.orthogonal_` | 正交矩阵 | RNN、深层残差 |

两个公式写清楚，方便手推：

$$
\text{Xavier: } W \sim \mathcal{U}(-a, a), \qquad a = \text{gain}\cdot\sqrt{\frac{6}{\text{fan\_in}+\text{fan\_out}}}
$$

$$
\text{Kaiming: } \mathrm{std}(W) = \frac{\text{gain}}{\sqrt{\text{fan\_in}}}, \qquad \text{bound} = \sqrt{3}\,\mathrm{std}(W)
$$

`sigmoid` 的 gain 是 1，`relu` 是 $\sqrt{2}$，可用 `nn.init.calculate_gain("relu")` 直接查。

**末尾的下划线表示原地修改**。`nn.init.xavier_uniform_` 返回被修改后的张量，但更重要的是它直接改写了传进去的那个张量。这一点和 `tensor.add_()`、`tensor.zero_()` 是同一套命名约定。

## 2.3 按名字逐层初始化

理解「参数名是路径」之后，最直接的写法就是遍历名字：

```python
def init_model(model):
    for name, param in model.named_parameters():
        if "weight" in name:
            nn.init.xavier_uniform_(param)
        elif "bias" in name:
            nn.init.zeros_(param)
    return model


model = init_model(model)
print(model.hidden.bias.abs().sum())   # tensor(0.)
```

验证一下效果（对 256×20 的权重跑 xavier，理论上界 $a=\sqrt{6/276}=0.1474$）：

```python
w = torch.empty(256, 20)
nn.init.xavier_uniform_(w)
print(w.min().item(), w.max().item())   # -0.1474, 0.1472 附近
print(w.std().item())                   # 0.0859 约等于 a/sqrt(3) = 0.0851
```

用 `name` 做字符串匹配简单粗暴，但也有风险：`nn.Linear` 之外的层（比如 `nn.Conv2d` 的 `weight` 是四维）也会被同一个分支命中，形状不同、初始化策略往往也不同。所以更稳妥的是**按类型判断**，用 `apply()`。

## 2.4 用 `apply()` 递归初始化

`nn.Module.apply(fn)` 会先对每个子模块（深度优先）调用 `fn`，再对自己调用：

```python
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


model = MyModel()
model.apply(init_weights)
```

好处是：只认类型、不认名字，嵌套几层都能覆盖；而且新增层时不用改初始化代码。`apply` 里的 `fn` 必须返回 `None`（或返回被修改的模块），不要返回别的值。

## 2.5 冻结部分参数

迁移学习常把 backbone 冻住，只训练最后的头：

```python
for name, param in model.named_parameters():
    if name.startswith("hidden"):
        param.requires_grad_(False)      # 冻结
    else:
        param.requires_grad_(True)       # 确保解冻

# 确认：只有 output 层的参数还在求导
print([(n, p.requires_grad) for n, p in model.named_parameters()])
# [('hidden.weight', False), ('hidden.bias', False),
#  ('output.weight', True), ('output.bias', True)]
```

注意：冻结必须在创建优化器**之前**（或者优化器里过滤），因为优化器持有的是建它时传进去的参数引用列表。即使一个参数 `requires_grad=False`，只要它还在 `model.parameters()` 里，`optimizer.step()` 仍会去更新它的 `.grad`——通常因为 `.grad` 是 `None` 所以无害，但配合 weight decay（如 AdamW）时可能仍有副作用。更干净的做法：

```python
trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=1e-2)
```

还有一种更彻底的「冻结」：`model.eval()` 只改行为（关掉 Dropout、BatchNorm 用滑动统计量），**并不停止求导**；`torch.no_grad()` 只停求导，**不改行为**。两者经常要一起用：

```python
model.eval()
with torch.no_grad():
    pred = model(x)
```

---

# 三、保存与加载：参数与计算图

这里要分清楚三件事，很多人混在一起：

1. **数据/张量**：`torch.save` / `torch.load`，本质是 pickle + 张量二进制；
2. **模型参数**：`state_dict()` 是一堆张量组成的字典，用上面同样的一对函数存；
3. **计算图**：把「前向怎么算」序列化成与 Python 代码无关的形式，需要专门的导出器（`torch.export`、TorchScript、ONNX）。

## 3.1 存张量：先建立手感

```python
import torch

x = torch.arange(4)
torch.save(x, "x-file")
x2 = torch.load("x-file")
print(x2)                      # tensor([0, 1, 2, 3])

# 任意可 pickle 的容器都能存
torch.save({"a": torch.arange(4), "b": torch.zeros(4)}, "dict-file")
torch.save([torch.arange(4), torch.zeros(4)], "list-file")
```

文件里存的是**张量本身**（dtype、shape、数值），不存变量名。扩展名可以随便起，`torch.save` 不看后缀，只是习惯上写 `.pt` / `.pth` / `.data`。

加载到指定设备、指定精度也是在这里控制的：

```python
# 在只有 CPU 的机器上读 GPU 上存的权重
sd = torch.load("model_para.data", map_location="cpu")

# 也可以指定目标设备和 dtype
sd = torch.load("model_para.data", map_location=torch.device("cpu"))
```

注意这里的 `x2 = torch.load("x-file")` 是新对象，和原来的 `x` 没有共享内存。

## 3.2 只存 `state_dict`：官方推荐做法

```python
model = MyModel()
torch.save(model.state_dict(), "model_para.data")

# 加载：先建出结构完全相同的模型，再把权重灌进去
new_model = MyModel()
new_model.load_state_dict(torch.load("model_para.data", weights_only=True))
```

为什么推荐这种「**结构靠代码、权重靠文件**」的方式？

- 文件里只有张量，体积小、跨版本兼容性好；
- 不依赖模型类的定义位置和名字（`torch.save(model)` 一旦重构了类路径，旧文件就再也读不出来）；
- 结构改动是显式的，加载时立刻能发现不匹配；
- 加载时出了问题，`load_state_dict` 会给出精确的 key 名。

`load_state_dict` 是**原地写入**，返回的是 `_IncompatibleKeys` 而不是新模型，别把返回值当模型用：

```python
ret = new_model.load_state_dict(torch.load("model_para.data", weights_only=True))
print(ret)   # _IncompatibleKeys(missing_keys=[], unexpected_keys=[])
```

## 3.3 结构对不上怎么办

**情况一：多了/少了层，形状完全一致。** 用 `strict=False`，它会跳过不匹配的 key，并告诉你跳了哪些：

```python
class ModelWithExtraHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.output = nn.Linear(256, 10)
        self.extra = nn.Linear(10, 10)     # 新增的层

    def forward(self, x):
        return self.extra(self.output(torch.relu(self.hidden(x))))


ret = ModelWithExtraHead().load_state_dict(
    torch.load("model_para.data", weights_only=True), strict=False
)
print(ret)
# _IncompatibleKeys(missing_keys=['extra.weight', 'extra.bias'], unexpected_keys=[])
```

`missing_keys` 是「模型有、文件没有」，`unexpected_keys` 是「文件有、模型没有」。两者都只是被跳过，**被跳过的层保持原有初始化值**，所以通常还要再手动初始化一次。

**情况二：形状变了。** 即使 `strict=False` 也会报错，因为形状不匹配不属于「缺 key」：

```text
RuntimeError: Error(s) in loading state_dict for Model:
    size mismatch for output.weight: copying a param with shape torch.Size([10, 256])
    from checkpoint, the shape in current model is torch.Size([7, 256]).
```

这种只能手工按形状过滤——把匹配的 key 挑出来，剩下的留给新模型自己的初始化：

```python
class MyModel7(nn.Module):        # 输出维度从 10 改成了 7
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.output = nn.Linear(256, 7)

    def forward(self, x):
        return self.output(torch.relu(self.hidden(x)))


old = torch.load("model_para.data", weights_only=True)
new = MyModel7().state_dict()
compatible = {
    k: v for k, v in old.items()
    if k in new and new[k].shape == v.shape   # 形状一致才保留
}
ret = MyModel7().load_state_dict(compatible, strict=False)
print(ret)
# _IncompatibleKeys(missing_keys=['output.weight', 'output.bias'], unexpected_keys=[])
```

注意 `hidden.*` 被成功复用，`output.*` 因为形状对不上被过滤掉，于是它保持新建模型时的默认初始化。这种情况下的网络其实已经「半个新模型」了，通常还需要冻结或重训对应层。

## 3.4 存一个完整训练检查点

真实训练要能「断了接着跑」，所以不只要权重，还要优化器状态（Adam 的一阶/二阶矩）、epoch、学习率调度器、随机数状态：

```python
model = MyModel()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# 假装训练了一步，让优化器里有状态
loss = model(torch.randn(4, 20)).sum()
loss.backward()
optimizer.step()

ckpt = {
    "epoch": 3,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "loss": float(loss),
}
torch.save(ckpt, "ckpt.pt")

# 恢复
ckpt = torch.load("ckpt.pt", weights_only=False)
model = MyModel()
model.load_state_dict(ckpt["model"])
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
optimizer.load_state_dict(ckpt["optimizer"])
start_epoch = ckpt["epoch"] + 1
print(sorted(ckpt.keys()), start_epoch)   # ['epoch', 'loss', 'model', 'optimizer'] 4
```

`optimizer.state_dict()` 的结构是 `{"state": {参数索引: {"exp_avg": ...}}, "param_groups": [...]}`，里面 `param_groups` 保存着 `lr`、`weight_decay` 等超参——所以它能同时恢复学习率。

## 3.5 `weights_only` 默认值变了（2.6 起）

`torch.load` 用 pickle 反序列化，理论上可以在加载时执行任意代码，加载来路不明的 `.pt` 有安全风险。所以从 PyTorch 2.6 开始，`weights_only` 的默认值从 `False` 改成了 `True`：只允许加载「张量 + 基本 Python 类型（dict/list/int/str 等）」组成的对象。

实际影响：

- `state_dict`、`ckpt = {"epoch": 3, ...}` 这类纯数据字典 → 默认就能读，无需改动；
- `torch.save(model)` 存了整个 `nn.Module` → 默认加载会失败：

```text
_pickle.UnpicklingError: Weights only load failed. ... In PyTorch 2.6, we changed
the default value of the `weights_only` argument in `torch.load` from `False` to `True`.
```

要么显式 `torch.load(path, weights_only=False)`，要么改存 `state_dict`（推荐后者）。如果确实需要存自定义对象，可以用 `torch.serialization.add_safe_globals([...])` 白名单放行，而不是无脑关掉安全检查。

## 3.6 为什么不建议 `torch.save(model)`

```python
torch.save(model, "whole.pt")              # 能跑
model = torch.load("whole.pt", weights_only=False)   # 也能读回来
```

看起来很方便，问题是 pickle 存的是**类的引用路径**（如 `__main__.MyModel`）。一旦：改了类名、把类挪到别的文件、重命名了模块、对方环境里没有这个类，就会报 `AttributeError: Can't get attribute 'MyModel' on <module '__main__'>`。所以除了临时实验，一律存 `state_dict`。

## 3.7 导出计算图：`torch.export`（2.x 推荐）

`state_dict` 只保存了参数，**前向逻辑仍然活在 Python 代码里**。部署到 C++、移动端或别的推理引擎时，需要一个不依赖 Python 定义、只包含计算图的对象。PyTorch 2.x 给出的官方答案是 `torch.export`：它做一次 `torch.compile` 风格的追踪（基于 TorchDynamo），得到一个**不含 Python 控制流残留**的 `ExportedProgram`。

```python
import torch
import torch.nn as nn


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.output = nn.Linear(256, 10)

    def forward(self, x):
        return self.output(torch.relu(self.hidden(x)))


model = MyModel().eval()
example = torch.randn(1, 20)

# 第二个参数是位置参数元组：(args,)，不是路径
ep = torch.export.export(model, (example,))
print(type(ep))     # <class 'torch.export.exported_program.ExportedProgram'>

# 保存：图和参数一起进一个文件
torch.export.save(ep, "model.pt2")

# 加载
loaded_ep = torch.export.load("model.pt2")
print(loaded_ep)
```

用 `torch.export.export(model, ...)` 时最容易踩的坑是**参数位置**：它不是 `(model, path, example_inputs=...)` 这种签名，第二个参数必须是示例输入组成的元组。传字符串会被当成位置参数去追踪，直接报错。

加载回来的 `ExportedProgram` 打印出来就是整张图，能看到每一层的 aten 算子、张量形状和 dtype：

```text
ExportedProgram:
    class GraphModule(torch.nn.Module):
        def forward(self, p_hidden_weight: "f32[256, 20]", p_hidden_bias: "f32[256]",
                    p_output_weight: "f32[10, 256]", p_output_bias: "f32[10]", x: "f32[1, 20]"):
            linear: "f32[1, 256]" = torch.ops.aten.linear.default(x, p_hidden_weight, p_hidden_bias)
            relu: "f32[1, 256]" = torch.ops.aten.relu.default(linear)
            linear_1: "f32[1, 10]" = torch.ops.aten.linear.default(relu, p_output_weight, p_output_bias)
            return (linear_1,)
```

几个关键点：

- **图里参数的位置被显式标出来了**。`graph_signature` 会告诉你 `p_hidden_weight` 对应原模型的 `hidden.weight`：
  ```text
  Graph signature:
      # inputs
      p_hidden_weight: PARAMETER target='hidden.weight'
      p_hidden_bias: PARAMETER target='hidden.bias'
      ...
      x: USER_INPUT
  ```
  所以导出后的图和原模型参数是可以一一对应的，`ep.state_dict` 就是一个普通的 dict：
  ```python
  print(list(ep.state_dict.keys()))
  # ['hidden.weight', 'hidden.bias', 'output.weight', 'output.bias']
  ```
  注意在 2.8 里它是**属性**（dict），不是方法，写 `ep.state_dict` 而不是 `ep.state_dict()`。
- **要执行图，先取回模块**：
  ```python
  mod = loaded_ep.module()          # 返回一个 GraphModule（nn.Module 子类）
  print(mod(torch.randn(1, 20)).shape)   # torch.Size([1, 10])
  ```
- **形状默认是静态的**。上面导出时 `example` 是 batch=1，之后喂 batch=5 会报形状不匹配。需要变长 batch 时用 `dynamic_shapes` + `Dim`：
  ```python
  batch = torch.export.Dim("batch", min=1, max=64)
  ep = torch.export.export(
      model, (torch.randn(4, 20),), dynamic_shapes={"x": {0: batch}}
  )
  print(ep.module()(torch.randn(7, 20)).shape)   # torch.Size([7, 10])
  ```
- **导出要求 `eval()` + 无副作用**。训练态特有的行为（Dropout、BatchNorm 的 batch 统计）会被固化进图，所以要按部署态导出。
- **数据依赖的控制流导出不了**，比如 `if x.sum() > 0:`。这类要么改写成算子（如 `torch.where`），要么用 `torch.cond` 显式表达。

`torch.export` 相比老的 `torch.jit.trace` 更严格，也更可靠：它会做形状推断和算子合法性检查，导不出来的时候明确告诉你哪一行、哪个算子不支持，而不是悄悄生成一张错的图。

## 3.8 另一条路：TorchScript

老项目里还会见到 `torch.jit`：

```python
traced = torch.jit.trace(MyModel().eval(), torch.randn(1, 20))
torch.jit.save(traced, "traced.pt")
restored = torch.jit.load("traced.pt")
print(restored(torch.randn(1, 20)).shape)   # torch.Size([1, 10])
```

- `torch.jit.trace`：用示例输入跑一遍，把实际执行的算子记下来。**控制流会被固化**——`if` 分支当时走哪条，就只保留哪条；
- `torch.jit.script`：解析 Python 源码转成 TorchScript，能保留 `if`/`for`，但要求代码符合 TorchScript 子集（类型标注、不能用任意 Python 对象）。

现在新项目一般直接用 `torch.export`；TorchScript 属于维护状态，遇到老模型才需要。

## 3.9 导出 ONNX（跨框架部署）

ONNX 是跨框架的中间表示，给 TensorRT、ONNX Runtime、OpenVINO 之类用：

```python
# 需要额外安装：pip install onnx onnxscript
torch.onnx.export(
    MyModel().eval(),
    torch.randn(1, 20),
    "model.onnx",
    input_names=["x"],
    output_names=["logits"],
    dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},
)
```

PyTorch 2.6 之后默认走 Dynamo 版导出器（`dynamo=True`），对控制流的支持比老版 `trace` 好。导出后用 `onnx.checker.check_model("model.onnx")` 验证一下图是否合法。

## 3.10 三种方式对比

| 方式 | 存了什么 | 依赖 Python 类定义 | 能跨框架 | 典型用途 |
| --- | --- | --- | --- | --- |
| `state_dict` | 只存参数/缓冲张量 | 是（要重新建模型） | 否 | 训练断点、继续训练、权重发布 |
| `torch.export` | 计算图 + 参数 | 否 | 否（PyTorch 生态内） | 部署、图优化、`torch.compile` |
| ONNX | 计算图 + 参数（中立格式） | 否 | 是 | 跨引擎部署、移动端 |

保存策略可以概括成一句话：**训练过程存 `state_dict`，部署产物导出计算图，两者不要混用**。

---

# 四、常见坑

| 现象 | 原因 / 解决 |
| --- | --- |
| `cannot assign module before Module.__init__() call` | 忘了 `super().__init__()`，或把它写在了挂载层之后 |
| `parameters()` 为空，loss 不降 | 用原生 `list` / `dict` 存层，没走 `nn.ModuleList` / `nn.ModuleDict` |
| 参数没有跟着 `.to("cuda")` | 参数是用普通张量存的，应该用 `nn.Parameter` 或 `register_buffer` |
| `named_parameters()` 里少了某个共享层 | 去重行为：同一 `Parameter` 只保留第一个名字（`remove_duplicate=False` 可关掉） |
| `load_state_dict` 报 `size mismatch` | 网络结构改了但 `strict=False` 只能容忍缺 key，形状变了要手工过滤 |
| `load_state_dict` 报 `Unexpected key(s)` | 多了一层（如多存了 `module.` 前缀），或参数共享方式不一致 |
| 多卡保存后 key 多了 `module.` 前缀 | `DataParallel` / `DistributedDataParallel` 包了一层，加载前去掉前缀或保存时用 `model.module.state_dict()` |
| `torch.load` 报 `Weights only load failed` | 2.6+ 默认 `weights_only=True`，改存 `state_dict`，或确认可信后传 `weights_only=False` |
| `torch.load` 报 `Can't get attribute` | 用 `torch.save(model)` 存了整个模型，类名/路径变了；改为存 `state_dict` |
| `torch.export.export` 报参数错误 | 第二个参数应是 `(example_input,)` 元组，不是文件名 |
| 导出后喂不同 batch 报形状错误 | 导出时是静态形状，需要用 `dynamic_shapes` + `torch.export.Dim` |
| 导出报 `Could not guard` / 不支持的算子 | 前向里有数据依赖的控制流或未支持的 Python 逻辑 |
| 反传报 `modified by an inplace operation` | `forward` 里用了 `+=`、`.relu_()` 等原地操作 |

---

# 五、小结

## 5.1 整体脉络

```mermaid
flowchart TD
    A["nn.Module"] --> B["自定义模型类"]
    B --> B1["__init__ 声明层(会登记)"]
    B --> B2["forward 定义数据流"]
    B --> B3["Parameter / register_buffer 自定义状态"]
    B --> B4["Sequential / ModuleList / ModuleDict 组织结构"]
    B1 --> C["参数体系"]
    C --> C1["parameters / named_parameters 遍历"]
    C --> C2["state_dict 序列化"]
    C --> C3["nn.init 初始化"]
    C --> C4["apply() 按类型递归初始化"]
    C --> C5["requires_grad_ 冻结"]
    C2 --> D["保存与加载"]
    D --> D1["state_dict + 同一结构重建: 训练断点"]
    D --> D2["checkpoint 字典: epoch + optimizer + scheduler"]
    D --> D3["torch.export: 图 + 参数, 用于部署"]
    D --> D4["ONNX: 跨框架部署"]
```

## 5.2 API 速查

| 需求 | API |
| --- | --- |
| 定义模型 | `class Net(nn.Module)` + `super().__init__()` + `forward` |
| 可训练参数 | `nn.Parameter(tensor)` |
| 非训练状态 | `self.register_buffer(name, tensor, persistent=True)` |
| 容器 | `nn.Sequential`、`nn.ModuleList`、`nn.ModuleDict` |
| 遍历参数 | `parameters()`、`named_parameters()`、`named_buffers()` |
| 遍历结构 | `children()`、`named_children()`、`modules()`、`named_modules()` |
| 序列化状态 | `state_dict()`、`load_state_dict(sd, strict=True)` |
| 初始化 | `nn.init.xavier_uniform_`、`nn.init.kaiming_normal_`、`nn.init.zeros_`、`nn.init.constant_` |
| 递归初始化 | `model.apply(fn)` |
| 冻结 / 解冻 | `param.requires_grad_(False/True)` |
| 模式切换 | `model.train()`、`model.eval()`、`torch.no_grad()` |
| 存/读张量 | `torch.save(obj, path)`、`torch.load(path, map_location=..., weights_only=True)` |
| 导出计算图 | `torch.export.export(model, (x,))`、`torch.export.save/load`、`ep.module()` |
| 动态形状 | `torch.export.Dim("batch", min, max)` + `dynamic_shapes` |
| 老式脚本化 | `torch.jit.trace` / `torch.jit.script` + `torch.jit.save/load` |
| 跨框架 | `torch.onnx.export(..., dynamic_axes=...)` |

一句话概括这三部分：**`nn.Module` 把「层」变成一棵可递归遍历的树，`parameters()` / `state_dict()` 是这棵树的两种视图，`torch.export` 则把「这棵树怎么算」固化成一张与 Python 无关的图**。想清楚「我要的是权重、还是权重加结构、还是权重加结构加算子」，保存方式的选择就不会错。

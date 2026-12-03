---
title: 'PyTorch深度学习-池化层'
published: 2026-12-03 10:29:17
category: 学习笔记
tags: [学习笔记,深度学习,PyTorch,池化,CNN,下采样]
description: 从卷积网络为什么需要下采样讲起，给出最大池化与平均池化的定义、手算过程和输出形状公式，说明池化在降维、扩大感受野、局部平移鲁棒性上的作用与代价；再用纯 Python 从零实现支持填充、步幅和多通道的池化并与 PyTorch 对齐；最后梳理 nn.MaxPool2d、nn.AvgPool2d、自适应池化的参数、反向传播、全局平均池化与常见坑。
author: ganyuo
pinned: false
draft: false
comment: true
---

> 环境：Python 3.13 + `torch 2.14.0`，纯 CPU 即可，所有示例都在毫秒级完成
> 参考主线：《动手学深度学习》(d2l) 6.5 节「池化层」
> 约定：文中不加限定的「池化」，指二维池化，并且默认对每个通道单独做、不混合通道

| 章 | 内容 |
| --- | --- |
| 一、池化的定义与计算 | 为什么需要下采样、最大池化与平均池化的定义、手算例子、池化解决的五个问题、与卷积的对比、代价与现代替代方案 |
| 二、池化的参数与输出形状 | 窗口/步幅/填充、输出形状公式、默认步幅等于窗口大小、填充与 ceil_mode、多通道与 batch |
| 三、不使用 PyTorch 实现池化 | 纯 Python 最大池化、平均池化、通用版（填充/步幅）、多通道、自检、性能 |
| 四、PyTorch 的池化层 | 函数式接口、`nn.MaxPool2d` 与 `nn.AvgPool2d` 参数、`count_include_pad`、`ceil_mode`、返回索引与反池化、自适应池化、反向传播、全局平均池化、常见坑 |
| 五、小结 | 核心公式、关键结论、下一步 |

---

# 一、池化的定义与计算

## 1.1 为什么需要下采样

卷积层擅长提取特征，却不负责缩小尺寸。只要设置 `padding=1`，$3 \times 3$ 卷积就能让特征图的高宽保持不变。如果网络一直维持原分辨率，通道数又逐层翻倍，显存和计算量会迅速失控：

- $224 \times 224$ 的输入，64 通道特征图有 321 万个元素；
- 到 256 通道时，同一分辨率下就是 1285 万个元素，还只是**一层**的激活值。

另一方面，图像分类只关心「图里有没有猫」，不关心「猫在第几个像素」。把每个位置都算得那么精细，既浪费又容易过拟合。于是需要一种操作，**按固定规则把空间分辨率降下来，把信息浓缩到更少的单元里**。这就是池化（pooling）。

池化和卷积最大的不同是：**它没有任何可学习的参数**。窗口多大、怎么滑、取最大还是取平均，全部由人设定，训练过程不改变池化的行为。

## 1.2 二维池化的定义

给定输入矩阵 $\mathbf{X} \in \mathbb{R}^{n_h \times n_w}$、窗口大小 $k_h \times k_w$、步幅 $s$、填充 $p$，输出元素为：

$$
y_{i,j} = \max_{\substack{0 \le a < k_h \\ 0 \le b < k_w}} x_{i\cdot s + a,\; j\cdot s + b}
\qquad \text{（最大池化）}
$$

$$
y_{i,j} = \frac{1}{k_h k_w}\sum_{a=0}^{k_h-1}\sum_{b=0}^{k_w-1} x_{i\cdot s + a,\; j\cdot s + b}
\qquad \text{（平均池化）}
$$

下图是池化一次前向计算的数据流：输入按窗口切块，每块用一个固定的汇总方式压成一个值，再按原顺序拼回输出：

```mermaid
flowchart LR
    A["输入 (N, C, H, W)"] --> B["按 k×k 窗口、步幅 s 切块"]
    B --> C{"汇总方式"}
    C -->|"取最大"| D["最大池化"]
    C -->|"取平均"| E["平均池化"]
    D --> F["输出 (N, C, H', W')"]
    E --> F
```

注意图中的 $C$ 在输入和输出里是同一个数，切块和汇总都只在单个通道内部进行。

和卷积的加权求和相比，区别一目了然：

- **没有权重、没有偏置**，窗口内所有元素地位相同（平均池化），或者只保留最大的那个（最大池化）；
- **不做通道混合**，输入几个通道就输出几个通道，每个通道各自独立池化；
- **不改变通道数**，只改变高宽。

输出形状和卷积完全一样：

$$
n_h' = \left\lfloor \frac{n_h + 2p_h - k_h}{s_h} \right\rfloor + 1, \qquad
n_w' = \left\lfloor \frac{n_w + 2p_w - k_w}{s_w} \right\rfloor + 1
$$

## 1.3 手算例子

取一个 $4 \times 4$ 的输入，窗口 $2 \times 2$、步幅 2（窗口不重叠）：

$$
\mathbf{X} =
\begin{bmatrix}
0 & 1 & 2 & 3 \\
4 & 5 & 6 & 7 \\
8 & 9 & 10 & 11 \\
12 & 13 & 14 & 15
\end{bmatrix}
$$

四个窗口分别是左上、右上、左下、右下：

```text
窗口 (0,0)：0 1 / 4 5     → 最大 5，  平均 2.5
窗口 (0,1)：2 3 / 6 7     → 最大 7，  平均 4.5
窗口 (1,0)：8 9 / 12 13   → 最大 13， 平均 10.5
窗口 (1,1)：10 11 / 14 15 → 最大 15， 平均 12.5
```

$$
\text{最大池化} =
\begin{bmatrix}
5 & 7 \\
13 & 15
\end{bmatrix},
\qquad
\text{平均池化} =
\begin{bmatrix}
2.5 & 4.5 \\
10.5 & 12.5
\end{bmatrix}
$$

同一个输入，如果把窗口换成 $3 \times 3$、步幅 1，结果会变得更「平滑」：

```text
最大池化：10 11 / 14 15
平均池化： 5  6 /  9 10
```

窗口越大，一个输出值涵盖的原始区域越大，细节被压得越狠。这也是池化最核心的权衡：**用分辨率换感受野和计算量**。

## 1.4 池化解决了哪些问题

### 1.4.1 降低分辨率与计算量

$2 \times 2$、步幅 2 的池化把特征图高宽各减半，元素数量降到原来的四分之一：

$$
224 \times 224 \;\longrightarrow\; 112 \times 112 \;\longrightarrow\; 56 \times 56
$$

后续每一层的计算量、显存占用、数据传输量都随之下降。对深层网络来说，这是能把模型塞进显存的前提。

### 1.4.2 扩大感受野

池化本身没有参数，但它在感受野计算上和卷积层一样占一层。以「$3 \times 3$ 卷积 → $2 \times 2$ 最大池化 → $3 \times 3$ 卷积」为例：

| 层 | 窗口 | 步幅 | 感受野 | 跳跃距离 |
| --- | --- | --- | --- | --- |
| $3 \times 3$ 卷积 | 3 | 1 | 3 | 1 |
| $2 \times 2$ 最大池化 | 2 | 2 | $3 + 1 \times 1 = 4$ | 2 |
| $3 \times 3$ 卷积 | 3 | 1 | $4 + 2 \times 2 = 8$ | 2 |

三层之后，一个输出点已经能看到原图 $8 \times 8$ 的区域；如果三层全是步幅 1 的 $3 \times 3$ 卷积，感受野只有 7。池化用一次「无参数的降采样」换来了更快的感受野增长。

### 1.4.3 提供局部平移鲁棒性

对最大池化来说，只要窗口内的最大值没有变，目标在窗口内移动几个像素，输出就不变：

```text
窗口 A：0 0 / 0 9   → 最大 9
窗口 B：0 0 / 9 0   → 最大 9
窗口 C：9 0 / 0 0   → 最大 9
```

这就是常说的「平移不变性」。但要说得准确一些：

- 它只是**局部**的：目标跨过窗口边界，输出就会变；
- 平均池化只在「整体加一个常数」时保持不变，目标移动会改变窗口内的平均值；
- 真正的全局不变性要靠全局池化（整张图压成一个值），而不是几个 $2 \times 2$ 窗口。

所以更严谨的说法是「降低了对小范围平移的敏感度」，而不是「完全不受平移影响」。

### 1.4.4 保留显著特征、抑制噪声

最大池化只保留窗口内响应最强的值，相当于在每个小区域里挑出最像目标的那个位置，微弱噪声很难「赢过」强响应；平均池化则把窗口内的值摊平，起到平滑作用。

两者各有软肋：

- 最大池化对**孤立亮点**很敏感，一个异常大的值就能主导整个窗口；
- 平均池化会把异常值摊到整个窗口，边界和细节容易被模糊。

选择哪一种，取决于你更在意「保留最强响应」还是「保留整体强度」。

### 1.4.5 不增加参数

池化层没有权重，`parameters()` 是空的，因此：

- 不增加模型容量，也不增加过拟合风险；
- 不需要学习率、权重衰减、梯度裁剪这些与参数相关的配置；
- 反向传播只需要把梯度「分发」回原来的位置，不涉及参数更新。

此外，池化缩小了特征图，后面全连接层的输入维度也随之变小。例如 $32 \times 7 \times 7$ 接 10 类分类器，全连接层需要 $1568 \times 10$ 个权重；先用全局平均池化压成 $32$ 维，就只要 $32 \times 10$ 个。这一点在 4.6 节还会展开。

## 1.5 池化与卷积的对比

| | 卷积层 | 池化层 |
| --- | --- | --- |
| 可学习参数 | 有（核 + 偏置） | 无 |
| 运算 | 加权求和 | 取最大 / 取平均 |
| 通道数 | 可以改变 | 保持不变 |
| 通道混合 | 有（跨输入通道求和） | 无（逐通道独立） |
| 默认步幅 | 1 | 等于窗口大小 |
| 主要作用 | 提取特征 | 下采样、汇总 |
| 反向传播 | 更新核参数 | 只把梯度传回去 |

可以把池化理解成「一种固定的、无参数的卷积」：滑动方式一样，只是把「加权求和」换成了「取最大」或「取平均」。

## 1.6 池化的代价与现代做法

池化不是免费的，它的代价很明确：

- **丢失精确位置**。下采样之后，像素级的定位信息被丢弃。语义分割、关键点检测、超分辨率这类任务如果只靠池化，输出会变得很粗糙，所以 U-Net 这类网络要用跳跃连接把高分辨率特征接回来；
- **不可学习**。窗口大小和汇总方式固定，网络没法自己决定「哪些位置该保留、哪些该丢」。有些网络改用步幅为 2 的卷积做下采样，让降采样过程也带可学习参数；
- **可能丢细节**。最大池化只保留一个值，其余全部丢弃；平均池化会模糊边缘。

现代 CNN 里常见的折中方案：

1. **分类网络**：保留少量最大池化（通常在网络开头），最后用全局平均池化代替全连接层；
2. **轻量网络**：用深度可分离卷积和步幅卷积做下采样，减少池化的使用；
3. **密集预测任务**：用转置卷积、反池化或跳跃连接恢复分辨率。

---

# 二、池化的参数与输出形状

## 2.1 窗口、步幅、填充

池化只有三个超参数：

- **窗口大小** $k_h \times k_w$：一次汇总多大区域，常用 $2 \times 2$ 或 $3 \times 3$；
- **步幅** $s$：窗口每次移动多远，默认等于窗口大小；
- **填充** $p$：在输入四周补值，通常为 0，用来控制输出尺寸。

窗口小于步幅时会出现「空洞」，有些位置完全不参与池化；窗口大于步幅时窗口重叠，同一个值可能被多个输出使用。

## 2.2 输出形状公式

与卷积相同：

$$
n' = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1
$$

$4 \times 4$ 输入、$3 \times 3$ 窗口、步幅 1、无填充时：

$$
n' = \left\lfloor \frac{4 - 3}{1} \right\rfloor + 1 = 2
$$

所以输出是 $2 \times 2$。

## 2.3 默认步幅等于窗口大小

这是池化与卷积最容易混淆的一点：**卷积的默认步幅是 1，池化的默认步幅等于窗口大小**。

```python
import torch
from torch import nn

x = torch.arange(16.0).reshape(1, 1, 4, 4)

print(nn.MaxPool2d(3)(x).shape)             # torch.Size([1, 1, 1, 1])
print(nn.MaxPool2d(3, stride=1)(x).shape)   # torch.Size([1, 1, 2, 2])
```

同样是 $3 \times 3$ 窗口，不写 `stride` 时窗口每次跳 3 格，$4 \times 4$ 只放得下一个窗口；显式写 `stride=1` 才会逐像素滑动，得到 $2 \times 2$。

再看 $5 \times 5$ 输入：

```python
x = torch.arange(25.0).reshape(1, 1, 5, 5)

print(nn.MaxPool2d(3, padding=1)(x).shape)            # torch.Size([1, 1, 2, 2])
print(nn.MaxPool2d(3, padding=1, stride=2)(x).shape)  # torch.Size([1, 1, 3, 3])
```

前者的步幅被默认成 3，所以输出只有 $2 \times 2$；后者显式指定步幅 2，输出变成 $3 \times 3$。

## 2.4 填充与边界

池化的填充规则和卷积不太一样，尤其是最大池化：

- **最大池化**的填充值在语义上是 $-\infty$。这样补出来的位置永远不会「赢过」真实值，即使输入全是负数，边界输出也不会变成 0；
- **平均池化**的填充值是 0，并且默认把填充位置计入分母，也就是 `count_include_pad=True`。

用 $4 \times 4$ 的 `arange`、$3 \times 3$ 窗口、步幅 1、填充 1 验证：

```python
x = torch.arange(16.0).reshape(1, 1, 4, 4)

print(nn.MaxPool2d(3, stride=1, padding=1)(x)[0, 0])
# tensor([[ 5.,  6.,  7.,  7.],
#         [ 9., 10., 11., 11.],
#         [13., 14., 15., 15.],
#         [13., 14., 15., 15.]])
```

最后一行、最后一列出现重复值，是因为窗口越界时只有部分真实像素参与，最大值自然和相邻窗口相同。

平均池化的边界差异更明显：

```python
avg = nn.AvgPool2d(3, stride=1, padding=1)
avg_nopad = nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False)

print(f"{avg(x)[0, 0, 0, 0].item():.4f}", f"{avg_nopad(x)[0, 0, 0, 0].item():.4f}")
# 1.1111 2.5000
```

左上角窗口只覆盖 4 个真实像素，和为 10。计入填充时分母是 9，得到 1.1111；不计入时分母是 4，得到 2.5。**同一张图、同一层，边界值差了 2 倍多**，这就是 `count_include_pad` 必须搞清楚的原因。

## 2.5 多通道与 batch

池化对通道是「各管各的」：输入 $(N, C, H, W)$，输出 $(N, C, H', W')$，通道数 $C$ 不变，通道之间不发生任何运算。

```python
x = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]],
                   [[-1.0, -2.0], [-3.0, -4.0]]]])
print(nn.MaxPool2d(2)(x))
# tensor([[[[4.]],
#          [[-1.]]]])
```

第一个通道最大值是 4，第二个通道是 $-1$。注意第二个通道的结果不是 0：池化不会跨通道取最大，也不会用 0 去「垫」负值。

输入也可以不带 batch 维，写成 $(C, H, W)$，PyTorch 会把第一维当作通道。单张图做推理时忘了 `unsqueeze(0)` 通常不会报错，但输出会少一个维度，后面拼接时容易出问题。

---

# 三、不使用 PyTorch 实现池化

这一章不导入 `torch`、`numpy` 或任何第三方库，全部用 Python 列表实现。池化的逻辑比卷积简单：没有权重、没有乘法，只要「取窗口、汇总、写到输出」三步。

## 3.1 最大池化

```python
#--coding:utf-8--
# 纯 Python 实现的二维最大池化

def max_pool2d(x, pool_size, stride=None):
    """二维最大池化：x 是二维列表，步幅默认等于窗口大小"""
    ph, pw = pool_size
    if stride is None:
        sh, sw = ph, pw
    elif isinstance(stride, int):
        sh, sw = stride, stride
    else:
        sh, sw = stride

    oh = (len(x) - ph) // sh + 1
    ow = (len(x[0]) - pw) // sw + 1
    y = [[0.0] * ow for _ in range(oh)]

    for i in range(oh):
        for j in range(ow):
            # 用窗口第一个元素初始化，避免负值输入被 0 抢走
            best = x[i * sh][j * sw]
            for p in range(ph):
                for q in range(pw):
                    best = max(best, x[i * sh + p][j * sw + q])
            y[i][j] = best
    return y


if __name__ == "__main__":
    x = [[float(i * 4 + j) for j in range(4)] for i in range(4)]
    for row in max_pool2d(x, (2, 2)):
        print(row)
```

```text
[5.0, 7.0]
[13.0, 15.0]
```

有一个细节值得强调：`best` 必须用**窗口里的第一个元素**初始化，不能初始化成 0。否则输入全是负数时，0 会变成「最大值」，结果全错。这个坑在 3.3 节加填充时会再次出现。

## 3.2 平均池化

平均池化只是把「取最大」换成「求和再除以窗口面积」：

```python
def avg_pool2d(x, pool_size, stride=None):
    """二维平均池化：x 是二维列表，步幅默认等于窗口大小"""
    ph, pw = pool_size
    if stride is None:
        sh, sw = ph, pw
    elif isinstance(stride, int):
        sh, sw = stride, stride
    else:
        sh, sw = stride

    oh = (len(x) - ph) // sh + 1
    ow = (len(x[0]) - pw) // sw + 1
    y = [[0.0] * ow for _ in range(oh)]

    for i in range(oh):
        for j in range(ow):
            total = 0.0
            for p in range(ph):
                for q in range(pw):
                    total += x[i * sh + p][j * sw + q]
            y[i][j] = total / (ph * pw)
    return y


x = [[float(i * 4 + j) for j in range(4)] for i in range(4)]
for row in avg_pool2d(x, (2, 2)):
    print(row)
```

```text
[2.5, 4.5]
[10.5, 12.5]
```

## 3.3 通用版：填充与步幅

把填充和步幅接进来，先写一个可以指定填充值的补零函数：

```python
def zero_pad(x, padding, value=0.0):
    """在二维列表四周补 padding 圈，填充值为 value"""
    if padding == 0:
        return [row[:] for row in x]

    xh, xw = len(x), len(x[0])
    out = [[value] * (xw + 2 * padding) for _ in range(xh + 2 * padding)]
    for i in range(xh):
        for j in range(xw):
            out[i + padding][j + padding] = x[i][j]
    return out


def pool2d(x, pool_size, mode="max", stride=None, padding=0):
    """二维池化：mode 取 'max' 或 'avg'，步幅默认等于窗口大小"""
    ph, pw = pool_size
    if stride is None:
        sh, sw = ph, pw
    elif isinstance(stride, int):
        sh, sw = stride, stride
    else:
        sh, sw = stride

    oh = (len(x) + 2 * padding - ph) // sh + 1
    ow = (len(x[0]) + 2 * padding - pw) // sw + 1

    # 最大池化补 -inf，平均池化补 0
    fill = -float("inf") if mode == "max" else 0.0
    xp = zero_pad(x, padding, fill)

    y = [[0.0] * ow for _ in range(oh)]
    for i in range(oh):
        for j in range(ow):
            total = 0.0
            best = -float("inf")
            for p in range(ph):
                for q in range(pw):
                    v = xp[i * sh + p][j * sw + q]
                    total += v
                    best = max(best, v)
            y[i][j] = best if mode == "max" else total / (ph * pw)
    return y
```

和 3.1、3.2 两节相比，改动只有三处：

1. 输出尺寸公式里加上 $2p$ 并除以 $s$；
2. 取窗口时用 `i * sh + p`、`j * sw + q`；
3. 最大池化的填充值是 $-\infty$，不是 0。

第 3 点用一个全负数的例子就能验证：

```python
neg = [[-float(i * 4 + j + 1) for j in range(4)] for i in range(4)]
print(pool2d(neg, (3, 3), stride=1, padding=1)[0][0])
# -1.0
```

左上角窗口只覆盖 $-1, -2, -5, -6$ 四个真实值。补 $-\infty$ 时最大值是 $-1$；如果错误地补 0，结果会变成 0，比所有真实值都大。

平均池化这边，分母固定为 $k_h k_w$，等价于 PyTorch 的 `count_include_pad=True`。想模拟 `count_include_pad=False`，需要额外统计窗口内真实元素的个数，作为分母。

## 3.4 多通道

池化是逐通道独立的，所以多通道版本只要对每个通道调用一次单通道函数：

```python
def pool2d_multi(x, pool_size, mode="max", stride=None, padding=0):
    """多通道池化：x 是 C×H×W 三层列表，逐通道处理"""
    return [pool2d(ch, pool_size, mode, stride, padding) for ch in x]


channels = [
    [[float(i * 3 + j) for j in range(3)] for i in range(3)],
    [[float(i * 3 + j + 9) for j in range(3)] for i in range(3)],
]
print(pool2d_multi(channels, (2, 2)))
# [[[4.0]], [[13.0]]]
```

两个通道的值域分别是 $0 \sim 8$ 和 $9 \sim 17$，$3 \times 3$ 输入配 $2 \times 2$ 窗口、步幅 2，左上角窗口的最大值分别是 4 和 13，互不影响。

因为每个通道的池化互不影响，这个「列表推导」不是偷懒，而是语义上完全等价于 PyTorch 的行为。

## 3.5 自检：和手算结果对齐

```python
x = [[float(i * 4 + j) for j in range(4)] for i in range(4)]

assert max_pool2d(x, (2, 2)) == [[5.0, 7.0], [13.0, 15.0]]
assert avg_pool2d(x, (2, 2)) == [[2.5, 4.5], [10.5, 12.5]]
assert pool2d(x, (3, 3), stride=1) == [[10.0, 11.0], [14.0, 15.0]]

neg = [[-float(i * 4 + j + 1) for j in range(4)] for i in range(4)]
assert pool2d(neg, (3, 3), stride=1, padding=1)[0][0] == -1.0
```

这四条断言分别覆盖了：不重叠窗口、平均池化、重叠窗口、负数输入加填充。跑通之后，再和第四章的 `nn.MaxPool2d`、`nn.AvgPool2d` 对比，形状和数值都能对上。

## 3.6 性能：手写版和 PyTorch 差多少

$64 \times 64$ 输入、$2 \times 2$ 窗口的实测结果：

| 实现 | 单次耗时 | 相对速度 |
| --- | --- | --- |
| 纯 Python 四重循环 | 约 0.8 ms | 1× |
| PyTorch `F.max_pool2d`（CPU） | 约 0.02 ms | 约 40× |

差距比卷积小，原因在于池化没有乘加，主要是比较和取数，计算密度低、访存占比高；PyTorch 的优化空间没有矩阵乘法那么大。但 40 倍依然可观，而且输入越大、通道越多，差距越明显。

池化的实现通常也是「按块搬运 + 向量化比较」：把窗口内的数据连续读入，用 SIMD 指令一次比较多个值。手写版的价值仍然在于理解窗口和索引，生产环境直接用 `F.max_pool2d` / `F.avg_pool2d`。

---

# 四、PyTorch 的池化层

## 4.1 函数式接口

最底层的接口是 `torch.nn.functional` 里的两个函数：

```text
max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1,
           ceil_mode=False, return_indices=False)

avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False,
           count_include_pad=True, divisor_override=None)
```

输入形状是 $(N, C, H, W)$，也可以省略 batch 维写成 $(C, H, W)$；输出通道数与输入相同。

```python
import torch
from torch import nn

x = torch.arange(16.0).reshape(1, 1, 4, 4)

print(nn.functional.max_pool2d(x, 2)[0, 0])
# tensor([[ 5.,  7.],
#         [13., 15.]])

print(nn.functional.avg_pool2d(x, 2)[0, 0])
# tensor([[ 2.5000,  4.5000],
#         [10.5000, 12.5000]])
```

和 `F.conv2d` 不同，池化函数**连权重参数都没有**，调用时只需要输入和窗口大小。这也意味着它不存在「参数初始化」「是否需要梯度」这些问题。

## 4.2 `nn.MaxPool2d` 与 `nn.AvgPool2d`

模块版把函数包了一层，方便写进 `nn.Sequential`。参数对比如下：

| 参数 | `MaxPool2d` | `AvgPool2d` | 说明 |
| --- | --- | --- | --- |
| `kernel_size` | 必填 | 必填 | 窗口大小，写 `2` 等价于 `(2, 2)` |
| `stride` | 默认等于窗口 | 默认等于窗口 | 步幅 |
| `padding` | 0 | 0 | 四周填充圈数 |
| `dilation` | 1 | 不支持 | 窗口内元素的间隔 |
| `ceil_mode` | `False` | `False` | 输出尺寸向上取整 |
| `return_indices` | `False` | 不支持 | 是否返回最大值的位置 |
| `count_include_pad` | 不支持 | `True` | 平均时分母是否包含填充 |
| `divisor_override` | 不支持 | `None` | 自定义分母 |

验证一下「池化层没有参数」：

```python
print(list(nn.MaxPool2d(2).parameters()))   # []
print(list(nn.AvgPool2d(2).parameters()))   # []
```

`nn.MaxPool2d` 的 `dilation` 用来让窗口元素之间隔开取，效果类似空洞卷积；`AvgPool2d` 没有这个参数。一维和三维版本分别是 `MaxPool1d` / `AvgPool1d`、`MaxPool3d` / `AvgPool3d`，用法相同。

## 4.3 三个容易忽略的细节

### 4.3.1 `count_include_pad`

`AvgPool2d` 默认把填充位置计入分母。2.4 节已经看过差异：$4 \times 4$ 输入、$3 \times 3$ 窗口、填充 1 时，左上角的值在两种设置下分别是 1.1111 和 2.5。

什么时候该关掉它？当你不希望边界值被 0「稀释」时，比如特征图本身已经做过零填充、或者边界信息很重要。反过来，如果希望边界输出和内部输出在同一尺度上，保留默认值更合理。

`divisor_override` 则允许直接指定分母。例如把 $2 \times 2$ 平均池化的分母改成 1，就变成了「窗口求和」：

```python
print(nn.functional.avg_pool2d(x, 2, divisor_override=1)[0, 0])
# tensor([[10., 18.],
#         [42., 50.]])
```

### 4.3.2 `ceil_mode`

默认的 `floor` 会丢掉右边、下边不足一个窗口的部分。`ceil_mode=True` 改成向上取整，让最后一行/列也参与计算：

```python
x5 = torch.arange(25.0).reshape(1, 1, 5, 5)

print(nn.MaxPool2d(2, stride=2)(x5).shape)                  # torch.Size([1, 1, 2, 2])
print(nn.MaxPool2d(2, stride=2, ceil_mode=True)(x5).shape)  # torch.Size([1, 1, 3, 3])
```

$5 \times 5$ 按步幅 2 只能放下 2 个完整窗口，剩下 1 行 1 列被丢掉；开启 `ceil_mode` 后，最后一个窗口从第 4 行/列开始，只覆盖 1 个元素，也会输出。PyTorch 的规则是：**窗口起点必须落在输入或左/上填充区域内**，完全落在右/下填充区域的窗口会被忽略。

### 4.3.3 `return_indices` 与反池化

最大池化可以顺便返回每个最大值的位置：

```python
x = torch.tensor([[[[1.0, 2.0], [3.0, 0.0]]]])
values, indices = nn.MaxPool2d(2, return_indices=True)(x)
print(values.item(), indices.item())   # 3.0 2

print(nn.MaxUnpool2d(2)(values, indices)[0, 0])
# tensor([[0., 0.],
#         [3., 0.]])
```

索引是**输入特征图上的扁平下标**，所以 $2 \times 2$ 输入里最大值 3 的下标是 2。`MaxUnpool2d` 把这些值放回原来的位置，其余位置填 0。注意它不是池化的严格逆运算：被丢掉的值无法恢复，只能得到一个稀疏的「大概位置」图。分割网络里常用它配合跳跃连接恢复分辨率。

## 4.4 自适应池化

前面所有池化都要先算清楚窗口和步幅。`AdaptiveAvgPool2d` / `AdaptiveMaxPool2d` 换了个思路：**直接指定输出尺寸**，窗口大小和步幅由 PyTorch 自动推算。

```python
x = torch.arange(16.0).reshape(1, 1, 4, 4)

print(nn.AdaptiveAvgPool2d(2)(x)[0, 0])
# tensor([[ 2.5000,  4.5000],
#         [10.5000, 12.5000]])

print(nn.AdaptiveAvgPool2d(1)(x)[0, 0])
# tensor([[7.5000]])
```

输出尺寸也可以写成元组，比如 `AdaptiveAvgPool2d((3, 5))`。它甚至可以**放大**特征图（输出比输入大），此时窗口会重叠，具体划分由 PyTorch 按比例计算。

最常用的形式是 `AdaptiveAvgPool2d(1)`，也就是**全局平均池化**：不管输入是 $7 \times 7$ 还是 $13 \times 13$，都压成一个 $1 \times 1$ 的值。这样分类头就不再依赖输入分辨率。

## 4.5 池化的反向传播

池化没有参数，但梯度仍要穿过它回到前面的卷积层。两种池化的规则完全不同。

**最大池化**像路由器：梯度只传给窗口内最大值所在的位置，其余位置为 0。

```python
x = torch.tensor([[1.0, 3.0], [2.0, 4.0]], requires_grad=True)
nn.MaxPool2d(2)(x.reshape(1, 1, 2, 2)).sum().backward()
print(x.grad)
# tensor([[0., 0.],
#         [0., 1.]])
```

**平均池化**像均分器：梯度平均分给窗口内每个位置，每个位置拿到 $1/(k_h k_w)$。

```python
x = torch.tensor([[1.0, 3.0], [2.0, 4.0]], requires_grad=True)
nn.AvgPool2d(2)(x.reshape(1, 1, 2, 2)).sum().backward()
print(x.grad)
# tensor([[0.2500, 0.2500],
#         [0.2500, 0.2500]])
```

窗口重叠时，最大池化会出现「同一个位置被多个窗口选中」的情况，梯度会**累加**。下面这个 $3 \times 3$ 输入里，9 是四个 $2 \times 2$ 窗口共同的最大值：

```python
x = torch.zeros(1, 1, 3, 3)
x[0, 0, 1, 1] = 9.0
x.requires_grad_(True)
nn.MaxPool2d(2, stride=1)(x).sum().backward()
print(x.grad[0, 0])
# tensor([[0., 0., 0.],
#         [0., 4., 0.],
#         [0., 0., 0.]])
```

梯度是 4 而不是 1，因为四个窗口都把梯度传给了中心点。如果多个位置并列最大，PyTorch 只会把梯度给其中一个（通常是扁平下标最小的那个），不会平均分配。

## 4.6 全局平均池化：替代全连接分类头

传统 CNN 的结尾是「展平 + 全连接」：

```text
特征图 (32, 7, 7) → Flatten 成 1568 维 → Linear(1568, 10)
```

参数量是 $1568 \times 10 + 10 = 15{,}690$。换成全局平均池化，两条分支的差别只在最后一步：

```mermaid
flowchart LR
    A["特征图 32×7×7"] --> B["Flatten 成 1568 维"]
    B --> C["Linear(1568, 10) 共 15,690 个参数"]
    A --> D["全局平均池化 32×1×1"]
    D --> E["Linear(32, 10) 共 330 个参数"]
```

代码上就是先压成 $1 \times 1$、再展平接线性层：

```python
x = torch.rand(1, 32, 7, 7)
gap = nn.AdaptiveAvgPool2d(1)
print(gap(x).shape)                              # torch.Size([1, 32, 1, 1])
print(nn.Linear(32, 10)(gap(x).flatten(1)).shape)  # torch.Size([1, 10])
```

特征图先压成 $32 \times 1 \times 1$，再接 $32 \to 10$ 的线性层，参数量只有 $32 \times 10 + 10 = 330$，减少约 47 倍。

全局平均池化的好处：

- **参数量骤降**，过拟合风险随之下降；
- **输入分辨率无关**，$224 \times 224$ 和 $320 \times 320$ 的图都能接同一个分类头；
- **每个通道对应一个类别响应**，可解释性比全连接层好一些。

ResNet、MobileNet 等网络都采用这种结构。

## 4.7 形状速查与常见坑

### 4.7.1 形状速查

| 输入 $(N, C, H, W)$ | 层 | 输出 |
| --- | --- | --- |
| $(1, 1, 4, 4)$ | `MaxPool2d(2)` | $(1, 1, 2, 2)$ |
| $(1, 1, 4, 4)$ | `MaxPool2d(3)` | $(1, 1, 1, 1)$ |
| $(1, 1, 4, 4)$ | `MaxPool2d(3, stride=1)` | $(1, 1, 2, 2)$ |
| $(1, 1, 4, 4)$ | `MaxPool2d(3, stride=1, padding=1)` | $(1, 1, 4, 4)$ |
| $(1, 1, 5, 5)$ | `MaxPool2d(3, padding=1)` | $(1, 1, 2, 2)$ |
| $(1, 1, 5, 5)$ | `MaxPool2d(3, padding=1, stride=2)` | $(1, 1, 3, 3)$ |
| $(1, 1, 5, 5)$ | `MaxPool2d(2, stride=2, ceil_mode=True)` | $(1, 1, 3, 3)$ |
| $(1, 1, 4, 4)$ | `AdaptiveAvgPool2d(1)` | $(1, 1, 1, 1)$ |
| $(2, 3, 8, 8)$ | `MaxPool2d(2)` | $(2, 3, 4, 4)$ |

### 4.7.2 常见坑

**默认步幅不是 1。** 池化的默认步幅等于窗口大小，写 `MaxPool2d(3)` 时窗口每次跳 3 格。想要逐像素滑动，必须显式写 `stride=1`。

**池化不改变通道数。** 输入 64 通道，输出还是 64 通道。想降通道请用 $1 \times 1$ 卷积，不要指望池化。

**手写最大池化的填充值必须是 $-\infty$。** 补 0 会让负值输入的边界结果变成 0，和 PyTorch 不一致。这个坑在 3.3 节已经演示过。

**`count_include_pad` 会改变边界数值。** 平均池化默认把填充计入分母，边界值会偏小；需要和内部同尺度时，考虑关掉它。

**`ceil_mode` 会保留不完整窗口。** 输出尺寸变大，但最后一行/列的统计只基于部分元素，数值和内部不可比。

**三维输入会被当成 $(C, H, W)$。** 单张图推理时记得 `unsqueeze(0)`，否则输出少一维，后续 `flatten` 或拼接容易出错。

**池化层没有参数，不要写进优化器。** `parameters()` 为空，`optimizer = SGD(net.parameters())` 会自动跳过它；手动传 `nn.MaxPool2d(2).parameters()` 得到的是空列表，不会报错，但也什么都不会更新。

**过度池化会损失定位精度。** 分类任务影响不大，分割、检测、关键点任务要谨慎，通常用跳跃连接或步幅卷积替代。

**池化后尺寸要和跳跃连接对齐。** 和卷积一样，$(n + 2p - k)$ 不能被 $s$ 整除时，最后一段会被丢弃，拼接时容易出现「差一个像素」。

**`padding` 不能超过窗口的一半。** PyTorch 要求 `padding <= kernel_size / 2`，写 `MaxPool2d(2, padding=2)` 会直接报 `pad should be at most half of effective kernel size`。想保留更多边界信息，应该增大窗口，而不是一味加填充。

---

# 五、小结

## 5.1 核心公式

$$
\begin{aligned}
\text{最大池化：}\quad & y_{i,j} = \max_{\substack{0 \le a < k_h \\ 0 \le b < k_w}} x_{i\cdot s + a,\; j\cdot s + b} \\[4pt]
\text{平均池化：}\quad & y_{i,j} = \frac{1}{k_h k_w}\sum_{a=0}^{k_h-1}\sum_{b=0}^{k_w-1} x_{i\cdot s + a,\; j\cdot s + b} \\[4pt]
\text{输出形状：}\quad & n_h' = \left\lfloor \frac{n_h + 2p_h - k_h}{s_h} \right\rfloor + 1, \qquad
n_w' = \left\lfloor \frac{n_w + 2p_w - k_w}{s_w} \right\rfloor + 1
\end{aligned}
$$

## 5.2 关键结论

- **池化是无参数的下采样**：滑动方式和卷积一样，把加权求和换成取最大或取平均，训练过程不改变它；
- **默认步幅等于窗口大小**，这是它和卷积最容易混淆的地方；想要重叠窗口必须显式写 `stride`；
- **通道独立**：池化不混合通道，输入几个通道就输出几个通道；
- **最大池化保留最强响应，平均池化保留整体强度**；前者对孤立噪声敏感，后者会模糊细节；
- **池化带来的是局部平移鲁棒性**，不是全局不变性；全局不变性要靠全局池化；
- **填充语义不同**：最大池化补 $-\infty$，平均池化补 0 且默认计入分母；
- **反向传播**：最大池化把梯度路由到最大值位置，平均池化把梯度均分；窗口重叠时梯度累加；
- **现代网络更偏爱可学习的下采样**：步幅卷积、深度可分离卷积逐步取代池化，池化主要保留在网络开头和全局平均池化中。

## 5.3 下一步

池化本身内容不多，但它是理解 CNN 整体结构的一块拼图。继续往下走，可以关注：

1. **经典网络结构**：LeNet、AlexNet、VGG、ResNet 中池化放在哪里、为什么这样放；
2. **步幅卷积与池化的取舍**：什么情况下用 `stride=2` 的卷积替代池化；
3. **上采样与恢复分辨率**：转置卷积、`MaxUnpool2d`、插值，以及 U-Net 的跳跃连接；
4. **全局池化与注意力池化**：从 `AdaptiveAvgPool2d(1)` 到可学习的池化权重；
5. **池化对感受野和梯度的影响**：结合卷积层的感受野公式，算清一个深层网络的感受野。

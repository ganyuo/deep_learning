---
title: 'PyTorch深度学习-AlexNet'
published: 2026-12-05 17:33:11
category: 学习笔记
tags: [学习笔记,深度学习,PyTorch,AlexNet]
description: 梳理 AlexNet 的网络结构与关键改进，用 PyTorch 逐层实现并核对每层输出形状与参数量，最后在 Fashion-MNIST 上训练 10 轮，测试准确率达到 89.3%。
author: ganyuo
pinned: false
draft: false
comment: true
---

> 环境：PyTorch + torchvision，GPU 加速（RTX 显卡，CUDA 可用），Fashion-MNIST 数据集。
> 本文先讲 AlexNet 的来龙去脉，再把网络、数据管道、训练循环逐块写出来，最后对照实际训练日志分析结果。

| 章节 | 内容 |
| --- | --- |
| 一、AlexNet 介绍 | 背景、网络结构、相比 LeNet 的改进 |
| 二、用 PyTorch 实现 | 输出尺寸推导、网络定义、初始化、参数量核算 |
| 三、Fashion-MNIST 训练 | 数据预处理、训练流程、10 轮结果分析 |

---

# 一、AlexNet 介绍

## 1.1 它为什么重要

2012 年的 ImageNet 大规模视觉识别挑战赛（ILSVRC）上，Alex Krizhevsky、Ilya Sutskever 和 Geoffrey Hinton 提交的 AlexNet 以 **15.3%** 的 top-5 错误率夺冠，比第二名的 26.2% 低了将近 11 个百分点。这个差距在当时是断层式的，深度学习从此成为计算机视觉的主流方法。

AlexNet 并不是凭空出现的。它继承了 LeNet 的“卷积 + 池化 + 全连接”骨架，但把网络做深做宽（5 个卷积层 + 3 个全连接层，论文中约 6000 万参数），并第一次系统性地用上了 ReLU、Dropout、重叠最大池化、数据增强和双 GPU 训练这些手段。可以说，后来十年里绝大多数卷积网络的设计习惯，都能在这里找到源头。

## 1.2 网络结构

整体是“卷积特征提取 + 全连接分类”两段式结构：前面 5 层卷积不断把空间尺寸压下去、把通道数提上来，后面 3 层全连接把特征映射到 1000 类。

```mermaid
flowchart TD
    A["输入 1×224×224 灰度图"] --> B["Conv 11×11 / 96 / stride 4 / padding 1 + ReLU"]
    B --> C["MaxPool 3×3 / stride 2"]
    C --> D["Conv 5×5 / 256 / padding 2 + ReLU"]
    D --> E["MaxPool 3×3 / stride 2"]
    E --> F["Conv 3×3 / 384 / padding 1 + ReLU"]
    F --> G["Conv 3×3 / 384 / padding 1 + ReLU"]
    G --> H["Conv 3×3 / 256 / padding 1 + ReLU"]
    H --> I["MaxPool 3×3 / stride 2"]
    I --> J["Flatten 256×5×5 = 6400"]
    J --> K["Linear 4096 + ReLU + Dropout 0.5"]
    K --> L["Linear 4096 + ReLU + Dropout 0.5"]
    L --> M["Linear 10（Fashion-MNIST 类别数）"]
```

按 224×224 的输入逐层算下来，各层的输出尺寸和参数量如下（参数量 = 权重 + 偏置）：

| 层 | 配置 | 输出尺寸 | 参数量 |
| --- | --- | --- | --- |
| 输入 | — | 1×224×224 | 0 |
| Conv1 | 11×11, 96, stride 4, padding 1 | 96×54×54 | 11,712 |
| MaxPool1 | 3×3, stride 2 | 96×26×26 | 0 |
| Conv2 | 5×5, 256, padding 2 | 256×26×26 | 614,656 |
| MaxPool2 | 3×3, stride 2 | 256×12×12 | 0 |
| Conv3 | 3×3, 384, padding 1 | 384×12×12 | 885,120 |
| Conv4 | 3×3, 384, padding 1 | 384×12×12 | 1,327,488 |
| Conv5 | 3×3, 256, padding 1 | 256×12×12 | 884,992 |
| MaxPool3 | 3×3, stride 2 | 256×5×5 | 0 |
| Flatten | — | 6400 | 0 |
| FC1 | 6400 → 4096 | 4096 | 26,218,496 |
| FC2 | 4096 → 4096 | 4096 | 16,781,312 |
| FC3 | 4096 → 10 | 10 | 40,970 |
| 合计 | — | — | 46,764,746 |

有两个数字值得留意：

- 全连接层吃掉了约 **92%** 的参数（4304 万 / 4676 万），卷积层只占 8% 左右。这也是后来网络设计纷纷用全局平均池化替代大全连接层的原因。
- 卷积层的参数虽少，但计算量集中在这里，尤其是第一层 11×11 大卷积核在 54×54 分辨率上做卷积，开销相当可观。

## 1.3 相比 LeNet 的关键改进

把 AlexNet 和 1998 年的 LeNet-5 放在一起对比，差异一目了然：

| 对比项 | LeNet-5 | AlexNet |
| --- | --- | --- |
| 深度 | 2 卷积 + 3 全连接 | 5 卷积 + 3 全连接 |
| 激活函数 | Sigmoid / Tanh | ReLU |
| 池化 | 平均池化，窗口不重叠 | 最大池化，窗口重叠（3×3, stride 2） |
| 正则化 | 基本没有 | Dropout + 权重衰减 + 数据增强 |
| 输入尺寸 | 32×32 | 224×224（三通道彩色） |
| 训练硬件 | CPU | 两块 GTX 580，分组卷积 |
| 参数量 | 约 6 万 | 约 6000 万 |

几个设计选择背后的直觉：

- **ReLU**：Sigmoid 在饱和区梯度接近 0，深层网络容易出现梯度消失；ReLU 正区间导数恒为 1，收敛速度明显更快，论文里也提到训练时间因此大幅缩短。
- **重叠最大池化**：kernel 3、stride 2，相邻窗口有重叠，比不重叠池化保留了更丰富的信息，同时略微缓解过拟合。
- **Dropout**：全连接层参数量巨大，随机丢弃一半神经元相当于每次训练一个子网络，是当时最有效的正则化手段。
- **数据增强**：随机裁剪、水平翻转、颜色扰动，把有限的数据“变多”，等价于一种很强的先验。
- **局部响应归一化**（LRN）：对通道间响应做归一化，模仿生物神经元的侧抑制。后来的实验发现 BatchNorm 效果更好，LRN 基本退出了历史舞台，所以下面的实现里没有加。
- **分组卷积**：当年显存不够，把网络拆到两块 GPU 上各算一半通道。今天看这是“分组卷积”的雏形，但已经不属于必要设计。

---

# 二、用 PyTorch 实现 AlexNet

## 2.1 先把每层尺寸算清楚

卷积和池化的输出尺寸都可以用同一个公式推：

```text
H_out = floor((H_in + 2·padding − kernel_size) / stride) + 1
```

代入 224×224 的输入：

```text
Conv1: (224 + 2×1 − 11) / 4 + 1 = floor(53.75) + 1 = 54
Pool1: (54 − 3) / 2 + 1 = floor(25.5) + 1 = 26
Conv2: (26 + 2×2 − 5) / 1 + 1 = 26
Pool2: (26 − 3) / 2 + 1 = floor(11.5) + 1 = 12
Conv3/4/5: (12 + 2×1 − 3) / 1 + 1 = 12
Pool3: (12 − 3) / 2 + 1 = floor(4.5) + 1 = 5
Flatten: 256 × 5 × 5 = 6400
```

得到 256×5×5 = 6400 这个数字非常关键，因为全连接层第一层的输入维度必须与之严格对应。换句话说，**输入尺寸和全连接层是强耦合的**：如果哪天把输入改成 32×32 或者 112×112，就必须重新推导最后那个特征图的大小并修改 `nn.Linear` 的第一个参数，否则会直接报形状不匹配的错误。

## 2.2 网络定义

用 `nn.Sequential` 按顺序堆叠即可，每段卷积后面跟 ReLU，池化只在三个位置出现：

```python
import torch
from torch import nn

# AlexNet：输入 1×224×224 的单通道灰度图
alexnet = nn.Sequential(
    # 第 1 个卷积块：11×11 大卷积核，步长 4 直接把尺寸砍掉一半以上
    nn.Conv2d(1, 96, kernel_size=11, stride=4, padding=1),   # 224 -> 54
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=3, stride=2),                   # 54 -> 26
    # 第 2 个卷积块：卷积核缩小到 5×5，通道数加到 256
    nn.Conv2d(96, 256, kernel_size=5, padding=2),            # 26 -> 26
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=3, stride=2),                   # 26 -> 12
    # 第 3~5 个卷积层：连续三个 3×3 卷积，尺寸不变、只加深特征
    nn.Conv2d(256, 384, kernel_size=3, padding=1),           # 12 -> 12
    nn.ReLU(),
    nn.Conv2d(384, 384, kernel_size=3, padding=1),           # 12 -> 12
    nn.ReLU(),
    nn.Conv2d(384, 256, kernel_size=3, padding=1),           # 12 -> 12
    nn.ReLU(),
    # 最后一个池化：把 12×12 汇聚成 5×5
    nn.MaxPool2d(kernel_size=3, stride=2),                   # 12 -> 5
    # 全连接部分：两个 4096 维隐藏层，用 dropout 抑制过拟合
    nn.Flatten(),                                            # 256×5×5 -> 6400
    nn.Linear(6400, 4096),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(4096, 4096),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(4096, 10)                                      # Fashion-MNIST 共 10 类
)
```

与原始论文的差别只有三处：输入通道从 3 改成 1（灰度图）、输出从 1000 改成 10（类别数）、去掉 LRN。其余结构完全对齐。

## 2.3 打印各层输出形状

搭完网络先用一个张量“探路”，把每一层的输出形状打印出来，是最省事的检查方式：

```python
x = torch.rand(size=(1, 1, 224, 224))
for layer in alexnet:
    x = layer(x)
    print(layer.__class__.__name__, 'output shape:\t', x.shape)
```

实际输出如下，和 2.1 节手算的结果完全一致，说明网络结构和尺寸推导没错：

```text
Conv2d output shape:     torch.Size([1, 96, 54, 54])
ReLU output shape:       torch.Size([1, 96, 54, 54])
MaxPool2d output shape:  torch.Size([1, 96, 26, 26])
Conv2d output shape:     torch.Size([1, 256, 26, 26])
ReLU output shape:       torch.Size([1, 256, 26, 26])
MaxPool2d output shape:  torch.Size([1, 256, 12, 12])
Conv2d output shape:     torch.Size([1, 384, 12, 12])
ReLU output shape:       torch.Size([1, 384, 12, 12])
Conv2d output shape:     torch.Size([1, 384, 12, 12])
ReLU output shape:       torch.Size([1, 384, 12, 12])
Conv2d output shape:     torch.Size([1, 256, 12, 12])
ReLU output shape:       torch.Size([1, 256, 12, 12])
MaxPool2d output shape:  torch.Size([1, 256, 5, 5])
Flatten output shape:    torch.Size([1, 6400])
Linear output shape:     torch.Size([1, 4096])
ReLU output shape:       torch.Size([1, 4096])
Dropout output shape:    torch.Size([1, 4096])
Linear output shape:     torch.Size([1, 4096])
ReLU output shape:       torch.Size([1, 4096])
Dropout output shape:    torch.Size([1, 4096])
Linear output shape:     torch.Size([1, 10])
```

## 2.4 参数初始化

PyTorch 默认的初始化对这么深的网络偏随意，这里显式给卷积层和全连接层做 Xavier 均匀初始化，偏置清零：

```python
for layer in alexnet:
    if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
```

Xavier 初始化让每一层输出的方差尽量保持一致，前向信号不会逐层爆炸或衰减，反传梯度也更稳定。对 ReLU 网络严格说 Kaiming 初始化更合适，但在本任务里 Xavier 已经足够好用。

---

# 三、在 Fashion-MNIST 上训练

## 3.1 为什么用 Fashion-MNIST

ImageNet 有 128 万张图、约 140 GB，训练动辄数天，不适合本地演示。这里改用 Fashion-MNIST，并把 28×28 的图 `Resize` 到 224×224 模拟 ImageNet 的输入形态，重点验证网络结构和训练流程。

## 3.2 数据集与预处理

Fashion-MNIST 是 10 类服饰灰度图，训练集 6 万张、测试集 1 万张，单张 28×28，比手写数字 MNIST 更难，又足够轻量。

要让 28×28 的图喂进按 224×224 设计的 AlexNet，也可以改小第一层的卷积核和步长，但那样结构和论文就对不上了。本笔记选上采样，网络一行不用改，代价是计算量按面积放大 64 倍。

预处理只需要两步，注意 **`Resize` 必须放在 `ToTensor` 之前**，因为 `Resize` 作用在 PIL 图像上：

```python
import torchvision

trans = torchvision.transforms.Compose([
    torchvision.transforms.Resize((224, 224)),
    torchvision.transforms.ToTensor()
])

train_set = torchvision.datasets.FashionMNIST(
    root="data", train=True, transform=trans, download=True)
test_set = torchvision.datasets.FashionMNIST(
    root="data", train=False, transform=trans, download=True)
```

数据加载用 `DataLoader`，batch 取 256，训练集打乱、测试集不打乱：

```python
batch_size = 256
train_iter = torch.utils.data.DataLoader(
    train_set, batch_size, shuffle=True, num_workers=4)
test_iter = torch.utils.data.DataLoader(
    test_set, batch_size, shuffle=False, num_workers=4)
```

## 3.3 评估函数

评估时要注意两点：切到 `eval()` 模式关掉 Dropout，以及用 `torch.no_grad()` 省掉反传所需的中间变量：

```python
def evaluate_accuracy(data_iter, net, device=None):
    # 评估模式：关闭 dropout，BatchNorm 改用滑动统计量
    net.eval()
    if device is None:
        device = next(iter(net.parameters())).device
    else:
        net.to(device)
    correct = torch.zeros((), dtype=torch.float32, device=device)
    total = 0
    with torch.no_grad():
        for x, y in data_iter:
            x, y = x.to(device), y.to(device)
            # argmax 取出预测类别
            correct += (net(x).argmax(dim=1) == y).sum()
            total += y.shape[0]
    if total == 0:
        print("警告：预测样本总数为 0，无法计算准确率。")
        return 0.0
    return correct.cpu().item() / total
```

这里把 `correct` 也建在设备上，避免每个 batch 都做一次 GPU→CPU 的同步，减少不必要的开销。

## 3.4 训练函数

标准的五步循环：清零梯度 → 前向 → 算损失 → 反传 → 更新参数。

```mermaid
flowchart TD
    A["取一个 batch (x, y)"] --> B["optimizer.zero_grad() 清空梯度"]
    B --> C["前向计算 y_hat = net(x)"]
    C --> D["交叉熵损失 l = loss(y_hat, y)"]
    D --> E["l.backward() 反向传播"]
    E --> F["optimizer.step() 更新参数"]
    F --> G["累加损失与正确样本数"]
    G -->|"还有 batch"| A
    G -->|"epoch 结束"| H["在测试集上评估"]
    H -->|"进入下一轮"| A
```

```python
def train(net, train_iter, test_iter, num_epochs, lr, device=None):
    net.to(device)
    print("training on", device)
    # 优化器与损失函数
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    loss = nn.CrossEntropyLoss()
    for epoch in range(num_epochs):
        # 训练模式：启用 dropout
        net.train()
        train_loss = torch.zeros((), dtype=torch.float32, device=device)
        train_acc = torch.zeros((), dtype=torch.float32, device=device)
        train_total = 0
        for x, y in train_iter:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            y_hat = net(x)
            l = loss(y_hat, y)
            l.backward()
            optimizer.step()
            # 累加用于统计
            train_loss += l
            train_acc += (y_hat.argmax(dim=1) == y).sum()
            train_total += y.shape[0]
        test_acc = evaluate_accuracy(test_iter, net, device)
        print(f'epoch {epoch + 1},'
              f'loss {train_loss.cpu().item() / train_total:.4f}, '
              f'train acc {train_acc.cpu().item() / train_total:.3f}, '
              f'test acc {test_acc:.3f}')
```

`train_acc` 是“正确个数累加 / 总样本数”，得到的准确率可以直接看；而 `train_loss` 累加的是每个 batch 的平均损失，再除以样本总数，所以打印出来的数值会比真实损失小一个 batch 大小（256 倍），后面分析时会再说明。

## 3.5 主流程

把前面几块拼起来，设置学习率 0.05、训练 10 轮，并自动选择设备：

```python
lr = 0.05
num_epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
train(alexnet, train_iter, test_iter, num_epochs, lr, device)
```

## 3.6 训练结果

日志里确认了模型跑在 GPU 上（`training on cuda`），10 轮的实际结果：

| epoch | loss | train acc | test acc |
| --- | --- | --- | --- |
| 1 | 0.0042 | 0.602 | 0.771 |
| 2 | 0.0021 | 0.795 | 0.816 |
| 3 | 0.0017 | 0.837 | 0.823 |
| 4 | 0.0015 | 0.856 | 0.856 |
| 5 | 0.0014 | 0.868 | 0.874 |
| 6 | 0.0013 | 0.878 | 0.878 |
| 7 | 0.0012 | 0.883 | 0.876 |
| 8 | 0.0012 | 0.890 | 0.890 |
| 9 | 0.0011 | 0.894 | 0.889 |
| 10 | 0.0011 | 0.900 | 0.893 |

## 3.7 结果分析

**损失数值为什么这么小？** 打印的 loss 已经除以了样本总数 60000，相当于每个样本的真实损失又被 batch 大小 256 除了一次。换算回来，第 10 轮的平均交叉熵大约在 0.28 左右，对一个 10 分类任务、90% 准确率的模型来说是完全合理的。如果想让日志上的数字直接可读，可以把累加项换成 `l.item() * y.shape[0]`，用“损失 × 样本数”做加权求和，最后再除以总数。

**收敛速度很快。** 第 1 轮测试准确率就到 0.771，第 2 轮 0.816，之后每轮稳定提升一两个点。这和 ReLU 带来的快速收敛、Xavier 初始化让梯度尺度合适都有关系。

**泛化差距很小。** 最后训练准确率 0.900、测试准确率 0.893，只差 0.7 个百分点。Dropout 0.5 加上 6 万张训练样本，基本压住了过拟合；中间第 7 轮测试准确率略微回落（0.876），属于正常的波动。

**还有提升空间。** 从曲线形态看模型还没完全收敛，可以尝试：

- 把 epoch 加到 20～30，配合余弦退火或 StepLR 降低学习率；
- 加数据增强，比如 `RandomHorizontalFlip`（衣服左右翻转语义不变）和 `RandomCrop`；
- 换 Adam 或带动量的 SGD（`momentum=0.9`），前者对学习率更宽容；
- 用 Kaiming 初始化替换 Xavier，更贴合 ReLU；
- 想更快的话，把输入改成 96×96 并相应调整全连接层输入维度，精度损失很小但速度能提升一个量级。

---

# 四、小结

- AlexNet = 5 个卷积层 + 3 个全连接层，靠 ReLU、Dropout、重叠池化和数据增强在 2012 年把 ImageNet 的错误率拉低了一个数量级。
- 用 PyTorch 实现时，核心工作是把每层输出尺寸算对，尤其是 `Flatten` 之后的 **6400 = 256×5×5**，它决定了第一个全连接层的输入维度。
- 全连接层贡献了 92% 的参数量，卷积层贡献了大部分计算量，这是理解 CNN 效率问题的基本盘。
- 在 Fashion-MNIST 上把 28×28 上采样到 224×224 后直接复用原版结构，10 轮 SGD 训练得到 90.0% 训练准确率和 89.3% 测试准确率，说明网络结构和训练流程都是通的。
- 打印 loss 时要注意分母：把 batch 平均损失直接累加再除以样本数，会让数值缩小 256 倍，看起来“很完美”，实际分析时容易误判。

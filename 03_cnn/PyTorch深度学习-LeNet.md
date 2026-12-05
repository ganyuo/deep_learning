---
title: 'PyTorch深度学习-LeNet'
published: 2026-12-05 10:50:05
category: 学习笔记
tags: [学习笔记,深度学习,PyTorch]
description: 从 LeNet-5 的网络结构出发，用 PyTorch 逐层搭建该模型，并在 Fashion-MNIST 数据集上完成训练与评估，记录完整的训练过程、结果分析与改进方向。
author: ganyuo
pinned: false
draft: false
comment: true
---

> 环境：Python 3.x、PyTorch 2.x、torchvision；数据集为 Fashion-MNIST；代码在 CPU 和 GPU 上均可运行，本文的训练日志来自 CUDA 设备。

| 章节 | 主要内容 |
| --- | --- |
| 一、LeNet 介绍 | 诞生背景、网络结构、设计思想 |
| 二、使用 PyTorch 实现 LeNet | 模型搭建、形状检查、参数初始化 |
| 三、在 Fashion-MNIST 上训练 | 数据加载、训练循环、结果分析 |
| 四、总结 | 关键知识点回顾 |

---

# 一、LeNet 介绍

## 1.1 LeNet 的诞生

LeNet-5 由 Yann LeCun 等人在 1998 年的论文《Gradient-Based Learning Applied to Document Recognition》中提出，最初用于手写数字和银行支票的识别，是最早成功商用的**卷积神经网络**（convolutional neural network，CNN）之一。

在 LeNet 出现之前，图像识别通常依赖人工设计的特征，再交给分类器处理。LeNet 把特征提取和分类整合进同一个网络，通过反向传播端到端地学习卷积核参数，奠定了此后几十年 CNN 的基本范式：

- 用卷积层提取局部特征；
- 用池化层降低空间分辨率；
- 用全连接层完成最终分类。

今天常见的 AlexNet、VGG、ResNet 等网络，都是在 LeNet 这套骨架上不断加深、加宽和引入新结构演变而来的。因此，LeNet 非常适合作为学习卷积神经网络的第一个完整案例。

## 1.2 网络结构

下图是经典的 LeNet-5 结构示意图，输入是一张 32×32 的单通道图像，经过交替的卷积、池化后，由三个全连接层输出 10 个类别的得分。

![LeNet-5 网络结构示意图](./lenet.avif)

按现代实现的划分，原始 LeNet-5 不含输入层共有 7 层，其中 2 个卷积层、2 个池化层、3 个全连接层，各层的配置如下。

| 层 | 类型 | 配置 | 输出形状 |
| --- | --- | --- | --- |
| 输入 | 图像 | 单通道 32×32 | 1×32×32 |
| C1 | 卷积层 | 6 个 5×5 卷积核，步幅 1，无填充，Sigmoid | 6×28×28 |
| S2 | 池化层 | 2×2 平均池化，步幅 2 | 6×14×14 |
| C3 | 卷积层 | 16 个 5×5 卷积核，步幅 1，无填充，Sigmoid | 16×10×10 |
| S4 | 池化层 | 2×2 平均池化，步幅 2 | 16×5×5 |
| C5/F5 | 全连接层 | 16×5×5 → 120，Sigmoid | 120 |
| F6 | 全连接层 | 120 → 84，Sigmoid | 84 |
| 输出 | 全连接层 | 84 → 10 | 10 |

需要说明的是，原始论文中的 C5 是用 5×5 卷积核作用在 S4 上，输出 120×1×1，因为空间尺寸已经变成 1×1，现代实现通常直接把它写成全连接层；S2 和 S4 在原论文中也是带可学习参数的降采样层，这里按常见的平均池化来理解。此外，原始 C3 的 16 个特征图并没有全部连接 6 个输入通道，而是按一张稀疏连接表组合，现代实现为了简洁通常让 C3 与全部输入通道相连。

卷积层和池化层的输出尺寸可以用下面的公式计算：

$$
H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1
$$

其中 $H_{in}$ 是输入高度，$p$ 是填充大小，$k$ 是卷积核大小，$s$ 是步幅。以 C1 为例，输入 32、卷积核 5、无填充、步幅 1，输出就是 $32 - 5 + 1 = 28$。池化层同理，2×2、步幅 2 的池化会把特征图的长宽各缩小一半。

把张量形状的变化单独画出来，可以更直观地看出数据在网络中的流动过程。

```mermaid
flowchart
    A["输入 1×32×32"] --> B["卷积 C1 6×28×28"]
    B --> C["池化 S2 6×14×14"]
    C --> D["卷积 C3 16×10×10"]
    D --> E["池化 S4 16×5×5"]
    E --> F["展平 400"]
    F --> G["全连接 F5 120"]
    G --> H["全连接 F6 84"]
    H --> I["输出 10"]
```

## 1.3 设计思想

LeNet 虽然结构简单，但已经包含了卷积神经网络最核心的几个设计。

**局部连接与权值共享**。卷积核只与输入的一个小窗口相连，同一个卷积核在整张特征图上滑动，所有位置共享同一组参数。这样一来，参数数量只与卷积核大小和通道数有关，而与图像尺寸无关，大大减少了需要学习的参数。

**池化降采样**。池化层没有可学习参数，它把相邻区域的特征汇总成一个值，在保留主要信息的同时降低分辨率、扩大后续层的感受野，并带来一定的平移不变性。

**逐层抽象**。浅层卷积学习边缘、纹理等低级特征，深层卷积把它们组合成更复杂的形状，最后交给全连接层做分类。这种由局部到整体的层次化表达，是深度网络能够处理复杂视觉任务的关键。

**参数集中在少数层**。LeNet-5 的总参数量约为 6.17 万，其中第一个卷积层只有 156 个参数，第三个卷积层有 2416 个参数，而两个全连接层分别有 48120 和 10164 个参数。参数主要集中在前端的全连接层，这也是后来网络设计逐渐用卷积替代大型全连接层的原因之一。

---

# 二、使用 PyTorch 实现 LeNet

## 2.1 导入依赖

实现只需要 `torch`、`torchvision` 和 `torch.nn` 三个模块。先根据环境自动选择设备，后面把数据和模型都搬到同一个设备上。

```python
import torch
import torchvision
from torch import nn

# 有 GPU 就用 GPU，否则回退到 CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
```

## 2.2 搭建网络

PyTorch 提供了 `nn.Sequential`，可以把各层按顺序串起来，前向传播时数据会依次流过每一层。对于 LeNet 这种线性堆叠的结构，用 `nn.Sequential` 比手写 `forward` 更简洁。

数据集中的每张图片形状是 `(28, 28)`，没有通道维度，而 `nn.Conv2d` 要求输入为 `(N, C, H, W)`。因此在网络最前面加一个自定义的 `Reshape` 层，把输入整理成 `(N, 1, 28, 28)`。

```python
class Reshape(nn.Module):
    """把 (N, 28, 28) 或 (28, 28) 的输入整理成 (N, 1, 28, 28)"""

    def forward(self, x):
        return x.view(-1, 1, 28, 28)


# 定义 LeNet 模型
lenet = nn.Sequential(
    Reshape(),
    nn.Conv2d(1, 6, kernel_size=5, padding=2),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.Conv2d(6, 16, kernel_size=5),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.Flatten(),
    nn.Linear(16 * 5 * 5, 120),
    nn.Sigmoid(),
    nn.Linear(120, 84),
    nn.Sigmoid(),
    nn.Linear(84, 10)
)
```

这里保留 `Sigmoid` 和平均池化，是为了尽量贴近原始 LeNet；在实际项目中，ReLU 和最大池化通常收敛更快，后文的改进方向中会对比说明。

这里有一个容易忽略的细节：原始 LeNet-5 的输入是 32×32，而 Fashion-MNIST 的图片是 28×28。为了让后面 `16×5×5` 的特征图尺寸成立，代码在第一个卷积层设置了 `padding=2`。28×28 的输入上下左右各补 2 圈后等价于 32×32，卷积后仍然得到 28×28，于是后续尺寸依次为 14×14、10×10、5×5。

如果没有这个填充，各层尺寸会变成 24×24、12×12、8×8、4×4，展平后是 $16 \times 4 \times 4 = 256$，第一个全连接层的输入也要相应改成 256。理解这一点，比记住网络结构本身更重要。

另外，`nn.Flatten()` 默认从第 1 维开始展平，保留第 0 维的批量大小，因此一个批次的数据展平后形状是 `(N, 400)`。

## 2.3 检查每层输出形状

搭建完模型后，先用一个随机张量走一遍前向传播，确认每一层的输出形状符合预期。这一步能提前发现通道数、填充或全连接层输入维度写错的问题。

```python
x = torch.rand(size=(28, 28))
for layer in lenet:
    x = layer(x)
    print(layer.__class__.__name__, 'output shape:\t', x.shape)
```

输出如下：

```text
Reshape output shape:     torch.Size([1, 1, 28, 28])
Conv2d output shape:      torch.Size([1, 6, 28, 28])
Sigmoid output shape:     torch.Size([1, 6, 28, 28])
AvgPool2d output shape:   torch.Size([1, 6, 14, 14])
Conv2d output shape:      torch.Size([1, 16, 10, 10])
Sigmoid output shape:     torch.Size([1, 16, 10, 10])
AvgPool2d output shape:   torch.Size([1, 16, 5, 5])
Flatten output shape:     torch.Size([1, 400])
Linear output shape:      torch.Size([1, 120])
Sigmoid output shape:     torch.Size([1, 120])
Linear output shape:      torch.Size([1, 84])
Sigmoid output shape:     torch.Size([1, 84])
Linear output shape:      torch.Size([1, 10])
```

输入虽然是 `(28, 28)`，经过 `Reshape` 后变成了带批量维度和通道维度的 `(1, 1, 28, 28)`，最后的输出是 10 个类别的得分。

## 2.4 参数初始化

PyTorch 的 `nn.Linear` 和 `nn.Conv2d` 自带默认初始化，但默认方案更偏向 ReLU 激活。LeNet 使用的是 Sigmoid，配合 Xavier 均匀初始化更合适：它根据输入和输出的连接数缩放初始方差，让各层激活值的方差尽量保持稳定，从而缓解 Sigmoid 在深层的梯度消失问题。

```python
# 卷积层和全连接层的权重使用 Xavier 均匀初始化，偏置初始化为 0
for layer in lenet:
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
```

---

# 三、在 Fashion-MNIST 上训练 LeNet

## 3.1 数据集简介

Fashion-MNIST 由 Zalando 发布，常被用来替代手写数字数据集 MNIST。它包含 10 类服饰的灰度图片，每张 28×28，训练集 60000 张，测试集 10000 张。类别标签与名称的对应关系如下。

| 标签 | 类别 | 标签 | 类别 |
| --- | --- | --- | --- |
| 0 | T-shirt/top（T 恤） | 5 | Sandal（凉鞋） |
| 1 | Trouser（裤子） | 6 | Shirt（衬衫） |
| 2 | Pullover（套头衫） | 7 | Sneaker（运动鞋） |
| 3 | Dress（连衣裙） | 8 | Bag（包） |
| 4 | Coat（外套） | 9 | Ankle boot（短靴） |

相比 MNIST，Fashion-MNIST 的类内差异更大、类间差异更小，例如衬衫、外套和套头衫之间很容易混淆，因此更能体现模型的特征提取能力。

## 3.2 加载数据

使用 `torchvision.datasets.FashionMNIST` 下载并读取数据，用 `ToTensor` 把 PIL 图片转换成形状为 `(C, H, W)`、取值范围在 [0, 1] 的浮点张量。

```python
# 把图片转换为张量，并归一化到 [0, 1]
trans = torchvision.transforms.ToTensor()

train_set = torchvision.datasets.FashionMNIST(
    root="data", train=True, transform=trans, download=True)
test_set = torchvision.datasets.FashionMNIST(
    root="data", train=False, transform=trans, download=True)

print(len(train_set), len(test_set))
print(train_set[0][0].shape, train_set[0][1])
```

输出为：

```text
60000 10000
torch.Size([1, 28, 28]) 9
```

然后用 `DataLoader` 把数据集划分成小批次。训练集需要打乱顺序，避免模型学到样本排列带来的偶然规律；测试集不需要打乱，方便复现和统计。

```python
batch_size = 256

train_iter = torch.utils.data.DataLoader(
    train_set, batch_size, shuffle=True, num_workers=4)
test_iter = torch.utils.data.DataLoader(
    test_set, batch_size, shuffle=False, num_workers=4)
```

`num_workers=4` 表示用 4 个子进程并行读取数据。如果在 Windows 或某些交互式环境中报错，可以把它改成 0，让数据在主进程中加载；在 Windows 上还需要把训练代码放进 `if __name__ == '__main__':` 代码块中。

## 3.3 编写评估函数

评估时要把模型切换到 `eval()` 模式，并用 `torch.no_grad()` 关闭梯度计算。前者会关闭 Dropout、固定 BatchNorm 的统计量，后者可以显著减少显存占用并加快计算。虽然 LeNet 中没有这些层，但养成这个习惯对训练更大的网络很重要。

```python
def evaluate_accuracy(data_iter, net, device):
    """在给定数据集上计算分类准确率"""
    net.eval()
    correct = torch.zeros((), dtype=torch.float32, device=device)
    total = 0
    with torch.no_grad():
        for x, y in data_iter:
            x, y = x.to(device), y.to(device)
            y_hat = net(x).argmax(dim=1)
            correct += (y_hat == y).sum()
            total += y.shape[0]
    if total == 0:
        print("Warning: 预测样本总数为 0，无法计算准确率。")
        return 0.0
    return correct.cpu().item() / total
```

`argmax(dim=1)` 取出每个样本 10 个类别得分中最大的那个下标，作为预测类别；再与真实标签比较，统计预测正确的样本数。

## 3.4 编写训练函数

训练流程可以概括为五步：清空梯度、前向传播得到输出、计算损失、反向传播求梯度、更新参数。每个 epoch 结束后，在整个测试集上评估一次准确率。

```python
def train(net, train_iter, test_iter, num_epochs, lr, device):
    """训练模型并在每个 epoch 结束后输出训练与测试指标"""
    print("training on", device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        net.train()
        train_loss = 0.0
        train_correct = 0.0
        total = 0

        for x, y in train_iter:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()          # 清空上一轮的梯度
            y_hat = net(x)                 # 前向传播
            loss = loss_fn(y_hat, y)       # 计算交叉熵损失
            loss.backward()                # 反向传播
            optimizer.step()               # 更新参数

            # 按样本数加权累计，得到整个 epoch 的平均损失
            train_loss += loss.item() * y.shape[0]
            train_correct += (y_hat.argmax(dim=1) == y).sum().item()
            total += y.shape[0]

        test_acc = evaluate_accuracy(test_iter, net, device)
        print(f"epoch {epoch + 1}, loss {train_loss / total:.4f}, "
              f"train acc {train_correct / total:.3f}, test acc {test_acc:.3f}")
```

这里使用 `nn.CrossEntropyLoss`，它把 Softmax 和负对数似然合在了一起，因此网络的最后一层直接输出 10 个原始得分即可，不需要再加 Softmax。损失累计时乘以当前批次的样本数，再除以总样本数，得到的是真正的“每样本平均损失”，不会因为最后一个批次较小而产生偏差。

## 3.5 开始训练

把模型搬到设备上，设置学习率为 0.9、训练 20 个 epoch，然后调用训练函数。对 SGD 来说 0.9 是偏大的学习率，这样设置可以观察模型在大步长下的收敛表现，后期出现的准确率抖动也会在结果分析中说明。

```python
lenet.to(device)

lr = 0.9
num_epochs = 20
train(lenet, train_iter, test_iter, num_epochs, lr, device)
```

训练日志如下（没有固定随机种子，重新运行的结果会有小幅波动）：

```text
training on cuda
epoch 1, loss 2.3038, train acc 0.113, test acc 0.285
epoch 2, loss 1.1533, train acc 0.533, test acc 0.640
epoch 3, loss 0.8154, train acc 0.679, test acc 0.613
epoch 4, loss 0.6855, train acc 0.729, test acc 0.726
epoch 5, loss 0.6223, train acc 0.759, test acc 0.757
epoch 6, loss 0.5687, train acc 0.781, test acc 0.789
epoch 7, loss 0.5268, train acc 0.801, test acc 0.778
epoch 8, loss 0.4977, train acc 0.812, test acc 0.785
epoch 9, loss 0.4700, train acc 0.823, test acc 0.763
epoch 10, loss 0.4532, train acc 0.832, test acc 0.778
epoch 11, loss 0.4324, train acc 0.839, test acc 0.825
epoch 12, loss 0.4192, train acc 0.844, test acc 0.841
epoch 13, loss 0.4083, train acc 0.849, test acc 0.795
epoch 14, loss 0.3988, train acc 0.852, test acc 0.845
epoch 15, loss 0.3868, train acc 0.856, test acc 0.848
epoch 16, loss 0.3778, train acc 0.860, test acc 0.858
epoch 17, loss 0.3686, train acc 0.864, test acc 0.848
epoch 18, loss 0.3635, train acc 0.866, test acc 0.831
epoch 19, loss 0.3556, train acc 0.869, test acc 0.836
epoch 20, loss 0.3489, train acc 0.871, test acc 0.836
```

## 3.6 结果分析

从日志中可以看到几个明显的阶段：

- 第 1 个 epoch 结束时，训练准确率只有 0.113，接近 10 类随机猜测的水平，说明模型刚开始还没有学到有效特征；
- 第 1 到第 5 个 epoch，损失从 2.30 快速下降到 0.62，训练准确率上升到 0.759，卷积层逐渐学到了边缘和纹理等基础特征；
- 后续 epoch 损失继续缓慢下降，最终训练准确率为 0.871；测试准确率最高出现在第 16 个 epoch，为 0.858，最后一个 epoch 为 0.836。

初始损失为 2.3038，与 10 类均匀分布的交叉熵 $\ln 10 \approx 2.3026$ 非常接近，说明参数初始化和数据加载都是正常的。第 1 个 epoch 的训练准确率只有 0.113，测试准确率却有 0.285，这并不矛盾：训练准确率是整个 epoch 内所有批次的平均值，包含了模型尚未学好时的预测；测试准确率则是在该 epoch 全部参数更新完成后才评估的。

训练准确率和测试准确率最终相差约 0.035，说明模型没有出现严重的过拟合，主要问题在于模型容量和训练策略，而不是记住了训练集。测试准确率在后期上下抖动，例如第 16 个 epoch 为 0.858，第 18 个 epoch 又回落到 0.831，这和固定的较大学习率有关：优化器在最优点附近来回跳动，难以稳定收敛。

如果希望进一步提高准确率，可以从下面几个方向尝试。

| 改进方向 | 具体做法 | 预期效果 |
| --- | --- | --- |
| 调整学习率 | 把 0.9 降到 0.05～0.1，或使用 `StepLR`、余弦退火 | 减少后期震荡，测试准确率更稳定 |
| 更换激活函数 | 把 `Sigmoid` 换成 `ReLU` | 缓解梯度消失，收敛更快 |
| 更换池化方式 | 把 `AvgPool2d` 换成 `MaxPool2d` | 保留更显著的纹理特征 |
| 加入归一化 | 用数据集的均值和标准差做标准化，或加入 `BatchNorm2d` | 加快收敛，提升泛化能力 |
| 数据增强 | 随机水平翻转、随机裁剪 | 扩充样本多样性，抑制过拟合 |
| 正则化 | 在全连接层前加入 `Dropout` | 降低对特定神经元的依赖 |
| 增加训练轮数 | 配合学习率衰减训练 30～50 个 epoch | 让模型充分收敛 |

需要说明的是，LeNet 的参数量和特征提取能力都有限，经过调参后通常也只能在 Fashion-MNIST 上达到 0.88～0.90 左右的准确率。它的价值在于帮助理解卷积网络的基本组件和张量形状的变化，而不是追求最高的精度。真正想在 Fashion-MNIST 上取得更好的结果，可以换用更深的卷积网络，并配合批归一化和数据增强。

---

# 四、总结

LeNet 是一个结构完整、规模适中的卷积神经网络，本文围绕它完成了从结构理解到代码实现、再到数据集训练的完整流程。

- LeNet-5 由两个“卷积 + 激活 + 池化”的组合和三个全连接层构成，输入 32×32，输出 10 类得分；
- 卷积层通过局部连接和权值共享大幅减少参数，池化层负责降采样和扩大感受野；
- 用 `nn.Sequential` 可以按顺序搭建网络，自定义 `Reshape` 层负责补齐通道维度；
- 把 28×28 的 Fashion-MNIST 输入适配到 LeNet 时，需要在第一个卷积层加 `padding=2`，否则全连接层的输入维度要改为 256；
- 训练时按“清空梯度、前向传播、计算损失、反向传播、更新参数”的顺序循环，每个 epoch 结束后在测试集上评估；
- 本次训练最终训练准确率为 0.871，测试准确率为 0.836，学习和模型容量仍有提升空间。

掌握 LeNet 之后，再去看 AlexNet、VGG、ResNet 等网络，会发现它们只是在这套基本结构上做了加深、加宽和连接方式的改进。理解每一层的输入输出形状、参数量以及训练流程，是继续学习深度学习的基础。

#--coding:utf-8--
# NiN网络

import torch
import torchvision
from torch import nn
from tqdm import tqdm

# 计算在指定设备上模型的准确率
def evaluate_accuracy(data_iter, net, device=None):
    if isinstance(net, torch.nn.Module):
        net.eval()  # 评估模式, 这会关闭dropout
        if device is None:
            device = next(iter(net.parameters())).device
        else:
            net.to(device)
    correct = torch.zeros((), dtype=torch.float32, device=device)
    total = 0
    with torch.no_grad():
        for x, y in data_iter:
            if isinstance(x, list):
                x = [xx.to(device) for xx in x]
            else:
                x = x.to(device)
            y = y.to(device)
            y_hat = net(x).argmax(dim=1)
            correct += (y_hat == y).sum()
            total += y.shape[0]
    if total == 0:
        print("Warning: 预测样本总数为0，无法计算准确率。")
        return 0.0
    return correct.cpu().item() / total

# 训练模型
def train(net, train_iter, test_iter, num_epochs, lr, device=None):
    if isinstance(net, torch.nn.Module):
        net.eval()  # 评估模式, 这会关闭dropout
        if device is None:
            device = next(iter(net.parameters())).device
        else:
            net.to(device)
    print("training on", device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    loss = nn.CrossEntropyLoss()
    for epoch in range(num_epochs):
        net.train()
        train_loss = torch.zeros((), dtype=torch.float32, device=device)
        train_acc = torch.zeros((), dtype=torch.float32, device=device)
        train_total = 0
        # 用 tqdm 包装批次迭代器显示进度条；desc 显示轮次，leave=False 使每轮结束后清除旧进度条
        pbar = tqdm(train_iter, desc=f'epoch {epoch + 1}/{num_epochs}',
                    leave=False, disable=None)
        for x, y in pbar:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            y_hat = net(x)
            l = loss(y_hat, y)
            l.backward()
            optimizer.step()
            # l 是本批次的平均损失，乘以批内样本数后才能按样本数加权求平均
            train_loss += l * y.shape[0]
            train_acc += (y_hat.argmax(dim=1) == y).sum()
            train_total += y.shape[0]
            # 进度条右侧实时显示当前累计的 loss 和 acc
            pbar.set_postfix(loss=f'{train_loss.cpu().item() / train_total:.4f}',
                             acc=f'{train_acc.cpu().item() / train_total:.3f}')
        pbar.close()
        test_acc = evaluate_accuracy(test_iter, net)
        print(f'epoch {epoch + 1},'
              f'loss {train_loss.cpu().item() / train_total:.4f}, '
              f'train acc {train_acc.cpu().item() / train_total:.3f}, '
              f'test acc {test_acc:.3f}')

# 定义NiN块（mlpconv块）：普通卷积后接两个1x1卷积，
# 1x1卷积相当于对每个像素通道做全连接，增强非线性表达能力
def nin_block(in_channels, out_channels, kernel_size, strides, padding):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, strides, padding), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=1), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=1), nn.ReLU()
    )

# NiN网络
net = nn.Sequential(
    nin_block(1, 96, kernel_size=11, strides=4, padding=0),
    nn.MaxPool2d(kernel_size=3, stride=2),
    nin_block(96, 256, kernel_size=5, strides=1, padding=2),
    nn.MaxPool2d(kernel_size=3, stride=2),
    nin_block(256, 384, kernel_size=3, strides=1, padding=1),
    nn.MaxPool2d(kernel_size=3, stride=2),
    nn.Dropout(0.5),
    nin_block(384, 10, kernel_size=3, strides=1, padding=1),
    nn.AdaptiveAvgPool2d((1, 1)),
    nn.Flatten()
)

if __name__ == '__main__':

    x = torch.rand(size=(1, 1, 224, 224))
    # 输出各层shape
    for layer in net:
        x = layer(x)
        print(layer.__class__.__name__, 'output shape:\t', x.shape)

    # 读取数据集
    # 需要 224×224 的输入，因此在 ToTensor 之前先把图片缩放到该尺寸
    trans = torchvision.transforms.Compose([
        torchvision.transforms.Resize((224, 224)),
        torchvision.transforms.ToTensor()
    ])
    mnist_train = torchvision.datasets.FashionMNIST(
        root="data", train=True, transform=trans, download=True)
    mnist_test = torchvision.datasets.FashionMNIST(
        root="data", train=False, transform=trans, download=True)
    print(len(mnist_train), len(mnist_test))
    print(mnist_train[0][0].shape, mnist_train[0][1])

    # 初始化数据迭代器
    batch_size = 256
    train_iter = torch.utils.data.DataLoader(mnist_train, batch_size, shuffle=True, num_workers=4)
    test_iter = torch.utils.data.DataLoader(mnist_test, batch_size, shuffle=False, num_workers=4)

    # 初始化模型参数，卷积层和全连接层的权重使用xavier初始化，偏置初始化为0
    # 必须用 net.modules() 递归遍历：NiN 的卷积都包在 nin_block 返回的 Sequential 里，
    # 直接 for layer in net 只能拿到顶层子模块，一个卷积层都命中不了
    for layer in net.modules():
        if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    # 【梯度爆炸示例说明】
    # 这份代码按当前配置（lr=0.05、跑 10 个 epoch）训练时，前 8 个 epoch 的 loss/准确率都正常，
    # 第 9 个 epoch 开始 loss 变成 nan，第 10 个 epoch 依然是 nan，是一个很典型的梯度爆炸现场。
    # 原因有三层，层层叠加：
    # 1) 优化器是最“裸”的 SGD：没有 momentum、没有 weight decay、学习率全程不衰减，
    #    训练链路上也没有梯度裁剪兜底；后期本该小步微调，却仍在用 0.05 大步更新，
    #    遇到梯度尖峰就会直接冲出去。
    # 2) 上面的初始化用的是 xavier（gain=1），它原本是为 tanh/sigmoid 设计的，对 ReLU 偏小：
    #    12 个卷积逐层把激活缩小的结果是初始 logits 只有 1e-3 量级、输出接近均匀分布，
    #    为了让 logits 达到能分类的尺度，权重在训练中必须猛涨，
    #    越到后期越容易进入“权重大 -> 梯度大 -> 更新更大”的正反馈。
    #    对 ReLU 更合适的是 kaiming_uniform_(weight, nonlinearity='relu')。
    # 3) l.backward() 之后、optimizer.step() 之前没有任何保护：梯度一旦超出 float32 上限
    #    （约 3.4e38），参数就变成 inf，随后前向里 inf 参与运算得到 nan；而 nan 是不可逆的，
    #    参数被污染后后面所有 batch / epoch 都只会继续输出 nan。
    # 对应的修复方向：换成 kaiming 初始化、加 clip_grad_norm_(net.parameters(), 5.0)、
    # 并给学习率加衰减（或直接调小），这三招配合使用基本就不会再出现 nan。
    lr = 0.05
    num_epochs = 10
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train(net, train_iter, test_iter, num_epochs, lr, device)

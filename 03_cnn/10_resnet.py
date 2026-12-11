#--coding:utf-8--
# resnet残差网络

import torch
import torchvision
from torch import nn
from tqdm import tqdm

# 计算在指定设备上模型的准确率
def evaluate_accuracy(data_iter, net, device=None):
    if isinstance(net, torch.nn.Module):
        net.eval()  # 评估模式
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
        # 用 tqdm 包装批次迭代器显示进度条；desc 显示轮次，
        # leave=False 使每轮结束后清除旧进度条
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

# 残差块
class Residual(nn.Module):
    def __init__(self, input_channels,
                 num_channels, use_1x1conv=False, strides=1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, num_channels,
                               kernel_size=3, padding=1, stride=strides)
        self.conv2 = nn.Conv2d(num_channels, num_channels,
                               kernel_size=3, padding=1)
        if use_1x1conv:
            self.conv3 = nn.Conv2d(input_channels, num_channels,
                                   kernel_size=1, stride=strides)
        else:
            self.conv3 = None
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.bn2 = nn.BatchNorm2d(num_channels)
        # self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.conv1(x)
        y = self.bn1(y)
        y = nn.functional.relu(y)
        y = self.conv2(y)
        y = self.bn2(y)
        if self.conv3:
            x = self.conv3(x)
        y += x
        return nn.functional.relu(y)

# 使用pytorch实现resnet
net = nn.Sequential(
    nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
    Residual(64, 64, use_1x1conv=False, strides=1),
    Residual(64, 64, use_1x1conv=False, strides=1),
    Residual(64, 128, use_1x1conv=True, strides=2),
    Residual(128, 128, use_1x1conv=False, strides=1),
    Residual(128, 256, use_1x1conv=True, strides=2),
    Residual(256, 256, use_1x1conv=False, strides=1),
    Residual(256, 512, use_1x1conv=True, strides=2),
    Residual(512, 512, use_1x1conv=False, strides=1),
    nn.AdaptiveAvgPool2d((1, 1)),
    nn.Flatten(),
    nn.Linear(512, 10)
)

if __name__ == '__main__':

    x = torch.rand(size=(1, 1, 28, 28))
    # 输出各层shape：切到 eval 模式，让 BN 用滑动统计量且不更新它
    net.eval()
    with torch.no_grad():
        for layer in net:
            x = layer(x)
            print(layer.__class__.__name__, 'output shape:\t', x.shape)
    net.train()  # 恢复训练模式

    # 读取数据集
    trans = torchvision.transforms.Compose([
        torchvision.transforms.Resize((28, 28)),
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
    for layer in net.modules():
        if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    lr = 0.1
    num_epochs = 10
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train(net, train_iter, test_iter, num_epochs, lr, device)

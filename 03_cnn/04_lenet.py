#--coding:utf-8--
# LeNet网络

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

class Reshape(nn.Module):
    def forward(self, x):
        return x.view(-1, 1, 28, 28)

# 定义LeNet模型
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

if __name__ == '__main__':

    x = torch.rand(size=(28, 28))
    # 输出各层shape
    for layer in lenet:
        x = layer(x)
        print(layer.__class__.__name__, 'output shape:\t', x.shape)

    # 读取数据集
    trans = torchvision.transforms.ToTensor()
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
    for layer in lenet:
        if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    lr = 0.9
    num_epochs = 20
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train(lenet, train_iter, test_iter, num_epochs, lr, device)

#--coding:utf-8--
# batch norm 批量归一化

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

def batch_norm(x, gamma, beta, moving_mean, moving_var, is_training, eps=1e-5, momentum=0.9):
    if not is_training: # 推理阶段: 用滑动平均统计量, 不更新
        x_hat = (x - moving_mean) / torch.sqrt(moving_var + eps)
    else: # 训练阶段: 用当前 batch 的统计量, 并更新滑动平均
        assert len(x.shape) in (2, 4)
        if len(x.shape) == 2:
            mean = x.mean(dim=0)
            var = ((x - mean) ** 2).mean(dim=0)
        else:
            mean = x.mean(dim=(0, 2, 3), keepdim=True)
            var = ((x - mean) ** 2).mean(dim=(0, 2, 3), keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + eps)
        moving_mean = momentum * moving_mean + (1.0 - momentum) * mean
        moving_var = momentum * moving_var + (1.0 - momentum) * var
    y = gamma * x_hat + beta
    return y, moving_mean.data, moving_var.data

# Batch_Norm层
class Batch_Norm(nn.Module):
    def __init__(self, num_features, num_dims):
        super(Batch_Norm, self).__init__()
        shape = (1, num_features, 1, 1)
        if num_dims == 2:
            shape = (1, num_features)
        self.gamma = nn.Parameter(torch.ones(shape))
        self.beta = nn.Parameter(torch.zeros(shape))
        self.moving_mean = torch.zeros(shape)
        self.moving_var = torch.ones(shape)

    def forward(self, x):
        if self.moving_mean.device != x.device:
            self.moving_mean = self.moving_mean.to(x.device)
            self.moving_var = self.moving_var.to(x.device)
        y, self.moving_mean, self.moving_var = batch_norm(
            x, self.gamma, self.beta, self.moving_mean, self.moving_var,
            is_training=self.training)
        return y

# # 在LeNet上添加Batch_Norm层
# net = nn.Sequential(
#     nn.Conv2d(1, 6, kernel_size=5, padding=2),
#     Batch_Norm(6, num_dims=4),
#     nn.Sigmoid(),
#     nn.AvgPool2d(kernel_size=2, stride=2),
#     nn.Conv2d(6, 16, kernel_size=5),
#     Batch_Norm(16, num_dims=4),
#     nn.Sigmoid(),
#     nn.AvgPool2d(kernel_size=2, stride=2),
#     nn.Flatten(),
#     nn.Linear(16 * 5 * 5, 120),
#     Batch_Norm(120, num_dims=2),
#     nn.Sigmoid(),
#     nn.Linear(120, 84),
#     Batch_Norm(84, num_dims=2),
#     nn.Sigmoid(),
#     nn.Linear(84, 10)
# )

# 使用pytorch的BatchNorm层
net = nn.Sequential(
    nn.Conv2d(1, 6, kernel_size=5, padding=2),
    nn.BatchNorm2d(6),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.Conv2d(6, 16, kernel_size=5),
    nn.BatchNorm2d(16),
    nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.Flatten(),
    nn.Linear(16 * 5 * 5, 120),
    nn.BatchNorm1d(120),
    nn.Sigmoid(),
    nn.Linear(120, 84),
    nn.BatchNorm1d(84),
    nn.Sigmoid(),
    nn.Linear(84, 10)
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

    lr = 0.9
    num_epochs = 20
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train(net, train_iter, test_iter, num_epochs, lr, device)

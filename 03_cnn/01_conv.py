#--coding:utf-8--
# 卷积层

import torch
from torch import nn

# 互相关运算
def corr2d(x, k):
    h, w = k.shape
    y = torch.zeros((x.shape[0] - h + 1, x.shape[1] - w + 1))
    for i in range(y.shape[0]):
        for j in range(y.shape[1]):
            y[i, j] = (x[i:i+h, j:j+w] * k).sum()
    return y

# 二维卷积层
class Conv2D(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(kernel_size))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return corr2d(x, self.weight) + self.bias

if __name__ == '__main__':

    x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    k = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    print(corr2d(x, k))

    # 生成一个6×8的图像，其中前两列为1，后四列为0
    x = torch.ones(6, 8)
    x[:, 2:6] = 0
    print(x)
    k = torch.tensor([[1.0, -1.0]])
    y = corr2d(x, k)
    print(y)

    conv2d = nn.Conv2d(1, 1, kernel_size=(1, 2), bias=False)
    x = x.reshape(1, 1, 6, 8)
    y = y.reshape(1, 1, 6, 7)

    # 训练卷积层，让conv2d的权去拟合k = torch.tensor([[1.0, -1.0]])
    for i in range(10):
        y_hat = conv2d(x)
        l = (y_hat - y).pow(2).sum()
        l.backward()
        print(f'epoch {i + 1}, loss {l.item()}')
        conv2d.weight.data -= 3e-2 * conv2d.weight.grad
        conv2d.zero_grad()
    print(conv2d.weight.data.reshape((1, 2)))

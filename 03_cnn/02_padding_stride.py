#--coding:utf-8--
# 卷积层的填充和步幅

import torch
from torch import nn

# 互相关运算
def corr2d(x, k, padding=0, stride=1):
    kh, kw = k.shape
    xh, xw = x.shape

    if padding > 0:
        # 将输入张量加上padding
        temp_x = x
        x = torch.zeros((xh + 2 * padding, xw + 2 * padding))
        x[padding:padding + xh, padding:padding + xw] = temp_x

    y = torch.zeros((xh + 2 * padding - kh + 1) // stride,
                    (xw + 2 * padding - kw + 1) // stride)
    for i in range(y.shape[0]):
        for j in range(y.shape[1]):
            # 计算卷积的切片，要考虑步幅
            x_slice = x[i * stride:i * stride + kh, j * stride:j * stride + kw]
            y[i, j] = (x_slice * k).sum()
    return y

if __name__ == '__main__':
    x = torch.rand(6, 8)
    k = torch.rand(3, 3)
    y = corr2d(x, k)
    print(y.shape)

    # 填充
    y = corr2d(x, k, padding=1)
    print(y.shape)

    # 步幅
    y = corr2d(x, k, stride=2)
    print(y.shape)

    # 使用pytorch的卷积运算
    conv2d = nn.Conv2d(1, 1, kernel_size=(3, 3))
    y = conv2d(x.reshape(1, 1, 6, 8))
    print(y.shape)

    # 设置填充
    conv2d = nn.Conv2d(1, 1, kernel_size=(3, 3), padding=1)
    y = conv2d(x.reshape(1, 1, 6, 8))
    print(y.shape)

    # 设置步幅
    conv2d = nn.Conv2d(1, 1, kernel_size=(3, 3), stride=2)
    y = conv2d(x.reshape(1, 1, 6, 8))
    print(y.shape)
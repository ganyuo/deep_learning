#--coding:utf-8--
# 池化层

import torch
from torch import nn

def pool2d(x, pool_size, mode='max', padding=0, stride=1):
    p_h, p_w = pool_size
    xh, xw = x.shape

    if padding > 0:
        # 将输入张量加上padding
        temp_x = x
        x = torch.zeros((xh + 2 * padding, xw + 2 * padding))
        x[padding:padding + xh, padding:padding + xw] = temp_x

    y = torch.zeros((xh + 2 * padding - p_h + 1) // stride,
                    (xw + 2 * padding - p_w + 1) // stride)
    for i in range(y.shape[0]):
        for j in range(y.shape[1]):
            x_slice = x[i * stride:i * stride + p_h, j * stride:j * stride + p_w]
            if mode == 'max':
                y[i, j] = x_slice.max()
            elif mode == 'avg':
                y[i, j] = x_slice.mean()
    return y

if __name__ == '__main__':
    # 测试pool2d函数
    x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    print(x)
    print(pool2d(x, (3, 3), 'max'))
    print(pool2d(x, (3, 3), 'max', padding=1))
    print(pool2d(x, (3, 3), 'avg'))
    print(pool2d(x, (3, 3), 'avg', stride=2))
    print()

    # pytorch的池化层
    x = torch.arange(25, dtype=torch.float32).reshape(1, 1, 5, 5)
    print(x)
    torch_pool = nn.AvgPool2d(kernel_size=(3, 3), padding=1)
    print(torch_pool(x))
    torch_pool = nn.MaxPool2d(kernel_size=(3, 3), padding=1)
    print(torch_pool(x)) # pytorch的池化层默认stride=kernel_size, 所以输出为2×2
    torch_pool = nn.MaxPool2d(kernel_size=(3, 3), padding=1, stride=2)
    print(torch_pool(x))
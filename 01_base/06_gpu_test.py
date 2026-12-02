#--coding:utf-8--
# 卷积神经网络

import torch
from torch import nn
from utils import utils

if __name__ == '__main__':
    # 测试utils.py中的try_gpu和try_all_gpus函数
    print(utils.try_gpu())
    print(utils.try_all_gpus())

    # 测试在GPU上创建张量
    x = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
    print(x.device)
    x = torch.ones(2, 3, device=utils.try_gpu())
    print(x.device)
    y = torch.rand(2, 3, device=utils.try_gpu(0))
    print(y)
    z = x + y
    print(z)

    # 测试在GPU上创建网络模型
    net = torch.nn.Sequential(nn.Linear(3, 1))
    net = net.to(device=utils.try_gpu())
    print(net(x))
    print(net[0].weight.data.device)

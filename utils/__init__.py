#--coding:utf-8--

import torch
import matplotlib.pyplot as plt

def try_gpu(i = 0):
    """如果存在，则返回gpu(i)，否则返回cpu()"""
    if torch.cuda.device_count() >= i + 1:
        return torch.device(f'cuda:{i}')
    return torch.device('cpu')

def try_all_gpus():
    """返回所有可用的GPU，如果没有GPU，则返回[cpu(),]"""
    devices = []
    for i in range(torch.cuda.device_count()):
        devices.append(torch.device(f'cuda:{i}'))
    if not devices:
        devices = [torch.device('cpu')]
    return devices

def plot_line(x, y, figsize=None, xlabel=None, ylabel=None, title=None):
    # 画出 y 随 x 变化的折线图，figsize、坐标轴标签和标题均为可选参数
    if figsize is not None:
        plt.figure(figsize=figsize)
    else:
        plt.figure()
    plt.plot(x, y)
    if xlabel is not None:
        plt.xlabel(xlabel)
    if ylabel is not None:
        plt.ylabel(ylabel)
    if title is not None:
        plt.title(title)
    plt.grid(True)

#--coding:utf-8--
# 序列模型，马尔科夫假设

import torch
from torch import nn
from torch.utils import data
from tqdm import tqdm
import matplotlib.pyplot as plt

# 训练模型
def train(net, train_iter, loss, num_epochs, lr, device=None):
    if isinstance(net, torch.nn.Module):
        net.eval()  # 评估模式
        if device is None:
            device = next(iter(net.parameters())).device
        else:
            net.to(device)
    print("training on", device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    for epoch in range(num_epochs):
        net.train()
        train_loss = torch.zeros((), dtype=torch.float32, device=device)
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
            train_total += y.shape[0]
            # 进度条右侧实时显示当前累计的 loss 和 acc
            pbar.set_postfix(loss=f'{train_loss.cpu().item() / train_total:.4f}')
        pbar.close()
        print(f'epoch {epoch + 1},'
              f'loss {train_loss.cpu().item() / train_total:.4f}')

def main():
    # 生成数据集
    t_num = 1000
    time = torch.arange(1, t_num + 1, dtype=torch.float32)
    x = torch.sin(0.01 * time) + torch.normal(0, 0.2, (t_num, ))

    # 生成训练样本和标签
    tau = 4
    features = torch.zeros((t_num - tau, tau))
    for i in range(tau):
        features[:, i] = x[i:t_num - tau + i]
    labels = x[tau:].reshape((-1, 1))

    batch_size = 16
    train_num = 600
    # 初始化数据迭代器
    data_set = data.TensorDataset(features[:train_num], labels[:train_num])
    train_iter = data.DataLoader(data_set, batch_size=batch_size, shuffle=True)

    # 初始化网络模型、权重和损失函数
    net = nn.Sequential(
        nn.Linear(4, 10),
        nn.ReLU(),
        nn.Linear(10, 1)
    )
    for layer in net.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
    loss = nn.MSELoss()

    # 开始训练
    lr = 0.01
    num_epochs = 10
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train(net, train_iter, loss, num_epochs, lr, device)

    # 查看训练结果
    net.to(torch.device('cpu'))
    with torch.no_grad():
        # 进行单步预测
        onestep_preds = net(features).reshape(-1)
        # 进行多步预测，预测train_num后的所有结果
        multistep_preds = torch.zeros(t_num)
        multistep_preds[: train_num] = x[: train_num]
        for i in range(train_num, t_num):
            multistep_preds[i] = net(multistep_preds[i - tau : i].reshape((1, -1)))

    # 把原始数据、单步预测、多步预测分别画在三个子图上，共享横坐标便于对比
    curves = [
        (time.numpy(), x.numpy(), 'original data'),
        (time[tau:].numpy(), onestep_preds.numpy(), 'one-step predictions'),
        (time.numpy(), multistep_preds.numpy(), 'multi-step predictions'),
    ]
    _, axes = plt.subplots(len(curves), 1, figsize=(8, 12), sharex=True)
    for ax, (xs, ys, title) in zip(axes, curves):
        ax.plot(xs, ys, label=title)
        ax.set_title(title)
        ax.set_xlabel('time')
        ax.set_ylabel('x')
        ax.legend()
        ax.grid(True)
    plt.tight_layout()
    plt.show()
    # 问题：多步预测不准确

if __name__ == "__main__":
    main()
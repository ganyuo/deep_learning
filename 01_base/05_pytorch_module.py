#--coding:utf-8--
# pytorch模型构造

import torch
import torch.nn as nn

# 自定义模型类，需要继承nn.Module类
class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__() # 调用父类nn.Module的构造函数
        # 自定义模型的层
        self.hidden = nn.Linear(20, 256)  # 输入维度为20，输出维度为256
        self.output = nn.Linear(256, 10)  # 输入维度为256，输出维度为10

    def forward(self, x):
        # 定义前向传播
        x = self.hidden(x)
        x = torch.relu(x)  # 使用ReLU激活函数
        x = self.output(x)
        return x

# 前向传播
def forward_pass():
    # 创建模型实例
    model = MyModel()
    print(model)

    # 创建一个随机输入张量，形状为(5, 20)
    input_tensor = torch.randn(5, 20)
    # 前向传播
    output_tensor = model(input_tensor)
    print("Output shape:", output_tensor.shape)  # 输出张量的形状

# 读取、初始化模型参数
def initialize_model():
    model = MyModel()

    # 初始化某个层的权重和偏置
    nn.init.xavier_uniform_(model.hidden.weight)  # 使用Xavier初始化隐藏层权重
    nn.init.zeros_(model.hidden.bias)  # 偏置初始化为0
    # xavier_uniform_和zeros_最后的下划线表示会修改输入的值，
    # 也就是调用xavier_uniform_和zeros_函数后，
    # model.hidden.weight和model.hidden.bias的值会被修改
    print(model.hidden.weight, model.hidden.bias)  # 打印隐藏层权重和偏置

    # 一次性初始化所有层的参数
    for name, param in model.named_parameters():
        if 'weight' in name:
            nn.init.xavier_uniform_(param)  # 使用Xavier初始化权重
        elif 'bias' in name:
            nn.init.zeros_(param)  # 偏置初始化为0
    return model

# 保存、读取文件
def save_and_load_file():
    # 保存张量
    x = torch.arange(4)
    # x = list(torch.arange(4), torch.zeros(4)) # 也可以存张量列表
    # x = {"tensor1": torch.arange(4), "tensor2": torch.zeros(4)} # 也可以存张量字典
    torch.save(x, "x-file")
    # 读取张量
    x2 = torch.load("x-file")
    print("Loaded tensor:", x2)

    # 保存模型参数
    model = MyModel()
    # state_dict()方法返回一个字典，包含了字符串到模型参数的映射
    torch.save(model.state_dict(), "model_para.data")
    # 创建一个新的模型实例
    new_model = MyModel()
    # 加载保存的模型参数
    new_model.load_state_dict(torch.load("model_para.data"))

    # 保存计算图，PyTorch 2.x 的新式导出
    ep = torch.export.export(model,
        "model.pt", example_inputs=torch.randn(1, 20))
    torch.save(ep, "model.pt2")
    # 读取计算图
    loaded_ep = torch.export.load("model.pt2")
    print("Loaded exported model:", loaded_ep)

if __name__ == "__main__":
    forward_pass()
    initialize_model()
    save_and_load_file()

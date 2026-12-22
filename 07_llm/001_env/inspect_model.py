# inspect_model.py：看模型结构、参数量与权重键名
import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "llm_dep/models/Qwen3-0.6B",
    dtype="auto",
    device_map="auto",
    use_kernels=False, # 取消从huggingface上下载预编译的优化算子内核
)
print("load model successed")
print(model)
print("参数总量: %.2f 亿" % (sum(p.numel() for p in model.parameters()) / 1e8))

# state_dict 的键长什么样
for name, tensor in list(model.state_dict().items())[:5]:
    print(name, tensor.shape, tensor.dtype)
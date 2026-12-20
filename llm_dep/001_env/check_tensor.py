# check_tensor.py：验证 Tensor 三要素与设备
import torch

print("PyTorch 版本:", torch.__version__)
print("CUDA 是否可用:", torch.cuda.is_available())
print("显卡型号:", torch.cuda.get_device_name(0))
print("显存总量: %.1f GiB" % (torch.cuda.get_device_properties(0).total_memory / 1024**3))

x = torch.randn(2, 3, dtype=torch.float16, device="cuda")
print("shape:", x.shape, "dtype:", x.dtype, "device:", x.device)

# 转到 CPU 再转 NumPy，注意要先释放计算图
print("转 NumPy:", x.float().cpu().numpy().shape)
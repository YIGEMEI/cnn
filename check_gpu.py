import torch
import torchvision

print("=== 安装验证 ===")
print(f"PyTorch版本: {torch.__version__}")
print(f"Torchvision版本: {torchvision.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    # 测试GPU计算
    x = torch.tensor([1.0, 2.0, 3.0]).cuda()
    y = x * 2
    print(f"GPU计算测试: {y}")
    print("✅ GPU环境配置成功！")
else:
    print("❌ 需要进一步排查")
import torch
from transformers import MambaConfig, MambaModel

# ===================== 核心步骤：替换 selective_scan 算子 =====================
# 导入纯 Python 版 selective_scan（CPU 可用）
from mamba_minimal import selective_scan_fn as selective_scan_fn_cpu

# 强制指定 CPU 设备
device = torch.device("cpu")
# 欺骗代码，避免检测到 CUDA 后自动调用 CUDA 算子
torch.cuda.is_available = lambda: False

# 替换 Transformers 中 Mamba 模型的底层算子
MambaModel._selective_scan_fn = selective_scan_fn_cpu

# ===================== 初始化模型并调试 =====================
# 1. 配置极小模型（CPU 仅能处理小尺寸）
config = MambaConfig(
    hidden_size=32,        # 模型维度，越小越好
    num_hidden_layers=1,   # 仅 1 层，减少计算量
    state_size=16,         # 状态维度，缩小
    vocab_size=1000,       # 小词汇表，仅调试
)

# 2. 初始化模型并强制 CPU
model = MambaModel(config).to(device)
model.eval()  # 推理模式，禁用梯度

# 3. 构造极小测试输入（CPU 仅能处理短序列）
batch_size = 1
seq_len = 16  # 序列长度 ≤ 32，否则 CPU 卡死
input_ids = torch.randint(0, 1000, (batch_size, seq_len), device=device)

# 4. 前向推理（CPU 调试核心）
with torch.no_grad():  # 禁用梯度，加速 CPU 计算
    try:
        outputs = model(input_ids)
        print(f"✅ CPU 调试成功！")
        print(f"输出隐藏层形状：{outputs.last_hidden_state.shape}")  # (1, 16, 32)
    except Exception as e:
        print(f"❌ 运行报错：{str(e)}")
        print("提示：确保所有张量/模型都在 CPU 上，且输入尺寸足够小")
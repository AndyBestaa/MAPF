compile = True
max_iters = 30000
lr_decay_iters = 30000

batch_size = 64  # 调整为合理的批次大小
n_layer = 5
n_head = 5
n_embd = 160

block_size = 256
gradient_accumulation_steps = 16  # 如果显存充足，可以保持；如果不够可以改为 8 或 4

init_from = 'scratch'  # 从头开始训练

# DDG settings
dagger_type = "ddg"
device_id = 0  # i.e. MAPF-GPT during data collection is run on device cuda:0
num_workers = 8  # number of workers during DDG
file_size = 50 * 2 ** 11  # number of observation-action pairs collected by each worker during single DDG iteration
max_ratio = 0.25  # maximum ratio of DDG data in training data
train_data_files = ["dataset/train", f"dataset/{dagger_type}"]  # to avoid overfitting on DDG data, we use both 1B MAPF-GPT dataset and DDG data for training
valid_data_file = "dataset/validation"

# ============================================
# 🚀 创新性技术配置（基于 NeurIPS 2025 Gated Attention）
# ============================================

# 1. Gated Attention 门控机制
elementwise_attn_output_gate = True  # 启用逐元素门控机制

# 2. QK Normalization 归一化
use_qk_norm = True  # 启用QK归一化，提升训练稳定性
rms_norm_eps = 1e-6  # RMSNorm的epsilon值


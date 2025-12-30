import matplotlib.pyplot as plt
import numpy as np

# 数据
agent_counts = [20, 22, 24, 26, 28, 30]
isr_2m_ddg_gated = [88.02, 87.94, 85.86, 82.28, 77.59, 74.52]
isr_2m_ddg = [86.33, 85.62, 82.77, 79.83, 74.64, 69.37]
isr_85m = [87.24, 85.31, 80.71, 79.18, 73.92, 70.53]

# 创建图形
plt.figure(figsize=(10, 6))

# 绘制三条曲线
plt.plot(agent_counts, isr_2m_ddg_gated, 'o-', linewidth=2, markersize=8, label='2M-DDG-Gated', color='#06A77D')
plt.plot(agent_counts, isr_2m_ddg, 's-', linewidth=2, markersize=8, label='2M-DDG', color='#2E86AB')
plt.plot(agent_counts, isr_85m, '^-', linewidth=2, markersize=8, label='85M', color='#E94F37')

# 设置标题和标签
plt.title('MUR', fontsize=16, fontweight='bold')
plt.xlabel('Robots Number', fontsize=12)
plt.ylabel('MUR (%)', fontsize=12)

# 设置纵坐标范围（不从零开始）
y_min = min(min(isr_2m_ddg_gated), min(isr_2m_ddg), min(isr_85m)) - 5
y_max = max(max(isr_2m_ddg_gated), max(isr_2m_ddg), max(isr_85m)) + 3
plt.ylim(y_min, y_max)

# 设置横坐标刻度
plt.xticks(agent_counts)

# 添加网格
plt.grid(True, linestyle='--', alpha=0.7)

# 添加图例
plt.legend(loc='best', fontsize=11)

# 调整布局
plt.tight_layout()

# 保存图片
plt.savefig('isr_comparison.png', dpi=150, bbox_inches='tight')
print("图片已保存为 isr_comparison.png")

# 显示图形（非交互式环境下注释掉）
# plt.show()

#!/usr/bin/env python3
"""
验证创新技术是否正确集成到 MAPF-GPT-DDG 中
"""

import torch
from gpt.model import GPT, GPTConfig
from loguru import logger

def test_configuration(config_name, **kwargs):
    """测试给定配置的模型"""
    logger.info(f"\n{'='*60}")
    logger.info(f"测试配置: {config_name}")
    logger.info(f"{'='*60}")
    
    # 创建配置
    config = GPTConfig(
        block_size=256,
        vocab_size=67,
        n_layer=3,
        n_head=4,
        n_embd=128,
        dropout=0.0,
        bias=False,
        **kwargs
    )
    
    # 实例化模型
    model = GPT(config)
    
    # 检查参数量
    total_params = model.get_num_params()
    logger.info(f"总参数量: {total_params:,}")
    logger.info(f"非嵌入参数量: {model.get_num_params(non_embedding=True):,}")
    
    # 检查配置
    logger.info(f"\n配置详情:")
    logger.info(f"  - 逐元素门控: {config.elementwise_attn_output_gate}")
    logger.info(f"  - QK 归一化: {config.use_qk_norm}")
    logger.info(f"  - RMS Norm eps: {config.rms_norm_eps}")
    
    # 检查第一个注意力层的配置
    first_attn = model.transformer.h[0].attn
    logger.info(f"\n第一层注意力配置:")
    logger.info(f"  - 门控启用: {first_attn.elementwise_attn_output_gate}")
    logger.info(f"  - QK Norm启用: {first_attn.use_qk_norm}")
    if first_attn.use_qk_norm:
        logger.info(f"  - Q Norm: {first_attn.q_norm}")
        logger.info(f"  - K Norm: {first_attn.k_norm}")
    
    # 测试前向传播
    logger.info(f"\n执行前向传播测试...")
    batch_size = 2
    seq_len = 32
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    try:
        with torch.no_grad():
            logits, loss = model(x, x)
        
        logger.info(f"✅ 前向传播成功！")
        logger.info(f"  - 输出形状: {logits.shape}")
        logger.info(f"  - 预期形状: ({batch_size}, {seq_len}, {config.vocab_size})")
        logger.info(f"  - 损失值: {loss.item():.4f}")
        
        # 检查输出是否有效
        assert logits.shape == (batch_size, seq_len, config.vocab_size), "输出形状不正确"
        assert not torch.isnan(logits).any(), "输出包含 NaN"
        assert not torch.isinf(logits).any(), "输出包含 Inf"
        assert not torch.isnan(loss), "损失为 NaN"
        
        logger.info(f"✅ 所有检查通过！")
        return True, total_params
        
    except Exception as e:
        logger.error(f"❌ 前向传播失败: {e}")
        return False, total_params


def main():
    logger.info("="*60)
    logger.info("MAPF-GPT-DDG 创新技术验证脚本")
    logger.info("="*60)
    
    results = {}
    
    # 测试 1: 原始配置（无创新）
    success, params = test_configuration(
        "原始配置（基线）",
        elementwise_attn_output_gate=False,
        use_qk_norm=False
    )
    results['baseline'] = (success, params)
    
    # 测试 2: 仅门控注意力
    success, params = test_configuration(
        "仅门控注意力",
        elementwise_attn_output_gate=True,
        use_qk_norm=False
    )
    results['gated_only'] = (success, params)
    
    # 测试 3: 仅 QK 归一化
    success, params = test_configuration(
        "仅 QK 归一化",
        elementwise_attn_output_gate=False,
        use_qk_norm=True,
        rms_norm_eps=1e-6
    )
    results['qknorm_only'] = (success, params)
    
    # 测试 4: 完整创新版
    success, params = test_configuration(
        "完整创新版（门控 + QK归一化）",
        elementwise_attn_output_gate=True,
        use_qk_norm=True,
        rms_norm_eps=1e-6
    )
    results['full_innovation'] = (success, params)
    
    # 汇总结果
    logger.info(f"\n{'='*60}")
    logger.info("测试结果汇总")
    logger.info(f"{'='*60}")
    
    baseline_params = results['baseline'][1]
    
    logger.info(f"\n{'配置':<25} {'状态':<10} {'参数量':<15} {'相对增量':<10}")
    logger.info("-" * 60)
    
    for name, label in [
        ('baseline', '原始配置'),
        ('gated_only', '仅门控'),
        ('qknorm_only', '仅QK归一化'),
        ('full_innovation', '完整创新版')
    ]:
        success, params = results[name]
        status = "✅ 通过" if success else "❌ 失败"
        increase = (params - baseline_params) / baseline_params * 100
        logger.info(f"{label:<25} {status:<10} {params:>12,}   {increase:>6.2f}%")
    
    # 最终判断
    all_passed = all(success for success, _ in results.values())
    
    logger.info(f"\n{'='*60}")
    if all_passed:
        logger.info("🎉 所有测试通过！您的创新技术已成功集成！")
        logger.info("\n准备好训练了：")
        logger.info("  python train.py gpt/config-2M-DDG-gated.py")
    else:
        logger.error("⚠️  部分测试失败，请检查配置。")
    logger.info(f"{'='*60}\n")
    
    return all_passed


if __name__ == "__main__":
    try:
        success = main()
        exit(0 if success else 1)
    except Exception as e:
        logger.exception(f"验证过程中出现错误: {e}")
        exit(1)


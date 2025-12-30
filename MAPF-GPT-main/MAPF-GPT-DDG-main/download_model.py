#!/usr/bin/env python3
"""
从 Hugging Face 下载 MAPF-GPT 模型权重
"""

import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download

# 可用的模型列表
AVAILABLE_MODELS = {
    '2M': 'model-2M.pt',
    '6M': 'model-6M.pt',
    '85M': 'model-85M.pt',
    '2M-DDG': 'model-2M-DDG.pt',
}

REPO_ID = 'aandreychuk/MAPF-GPT'
LOCAL_DIR = 'hf_weights'


def download_model(model_name: str):
    """下载指定的模型"""
    if model_name not in AVAILABLE_MODELS:
        print(f"❌ 错误：不支持的模型 '{model_name}'")
        print(f"可用模型: {', '.join(AVAILABLE_MODELS.keys())}")
        return False
    
    filename = AVAILABLE_MODELS[model_name]
    local_dir = Path(LOCAL_DIR)
    local_dir.mkdir(exist_ok=True)
    
    local_path = local_dir / filename
    
    # 检查文件是否已存在
    if local_path.exists():
        print(f"✓ 模型文件已存在: {local_path}")
        print(f"  文件大小: {local_path.stat().st_size / (1024*1024):.2f} MB")
        response = input("是否重新下载？(y/N): ")
        if response.lower() != 'y':
            print("跳过下载")
            return True
    
    print(f"\n开始下载模型: {model_name}")
    print(f"  文件名: {filename}")
    print(f"  保存位置: {local_path}")
    print(f"  仓库: {REPO_ID}")
    print(f"\n注意: 85M 模型约 1GB，下载可能需要一些时间...\n")
    
    try:
        downloaded_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            local_dir=local_dir,
            local_dir_use_symlinks=False
        )
        print(f"\n✓ 下载成功！")
        print(f"  文件位置: {downloaded_path}")
        print(f"  文件大小: {Path(downloaded_path).stat().st_size / (1024*1024):.2f} MB")
        return True
    except Exception as e:
        print(f"\n❌ 下载失败: {e}")
        print(f"\n提示:")
        print(f"  1. 检查网络连接")
        print(f"  2. 确保已安装 huggingface_hub: pip install huggingface_hub")
        print(f"  3. 如果使用代理，可能需要配置: export HF_ENDPOINT=...")
        return False


def main():
    parser = argparse.ArgumentParser(description='从 Hugging Face 下载 MAPF-GPT 模型')
    parser.add_argument('--model', type=str, 
                       choices=list(AVAILABLE_MODELS.keys()),
                       default='all',
                       help='要下载的模型名称 (默认: all，下载所有模型)')
    parser.add_argument('--list', action='store_true',
                       help='列出所有可用模型')
    
    args = parser.parse_args()
    
    if args.list:
        print("可用的模型:")
        for model_name, filename in AVAILABLE_MODELS.items():
            print(f"  {model_name:10s} -> {filename}")
        return
    
    if args.model == 'all':
        print("下载所有可用模型...\n")
        success_count = 0
        for model_name in AVAILABLE_MODELS.keys():
            print(f"\n{'='*60}")
            if download_model(model_name):
                success_count += 1
        print(f"\n{'='*60}")
        print(f"完成！成功下载 {success_count}/{len(AVAILABLE_MODELS)} 个模型")
    else:
        download_model(args.model)


if __name__ == "__main__":
    main()


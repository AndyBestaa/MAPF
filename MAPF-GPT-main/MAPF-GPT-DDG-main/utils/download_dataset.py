import os
import time
# 使用镜像源；必须在导入 huggingface_hub 之前设置
# 如需官方端点可注释本行
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import HfHubHTTPError
import httpx

repo_id = "aandreychuk/MAPF-GPT"
local_dir = "../dataset"

def download_with_retry(repo_id, repo_type, subfolder, filename, local_dir, max_retries=5, base_delay=2):
    """Download a file with retry logic for handling connection errors."""
    for attempt in range(max_retries):
        try:
            print(f"Downloading {subfolder}/{filename} (attempt {attempt + 1}/{max_retries})...")
            hf_hub_download(
                repo_id=repo_id, 
                repo_type=repo_type, 
                subfolder=subfolder, 
                filename=filename, 
                local_dir=local_dir,
                resume_download=True  # Enable resume for interrupted downloads
            )
            print(f"Successfully downloaded {subfolder}/{filename}")
            return True
        except (httpx.RemoteProtocolError, HfHubHTTPError, ConnectionError, Exception) as e:
            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)  # Exponential backoff
                print(f"Error downloading {subfolder}/{filename}: {e}")
                print(f"Retrying in {delay} seconds...")
                time.sleep(delay)
            else:
                print(f"Failed to download {subfolder}/{filename} after {max_retries} attempts: {e}")
                return False
    return False

# Download the 'validation' part
download_with_retry(repo_id=repo_id, repo_type='dataset', subfolder="validation", filename="chunk_0_part_0.arrow", local_dir=local_dir)

# Download the 'train' part
# reduce the number of chunks or parts if you don't need the whole dataset
# each file contains 2**21 input tensors and requires 512 MB of disk space
for chunk in range(50):
    for part in range(10):
        download_with_retry(repo_id=repo_id, repo_type='dataset', subfolder="train", filename=f"chunk_{chunk}_part_{part}.arrow", local_dir=local_dir)

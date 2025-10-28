import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import snapshot_download

snapshot_download("mlx-community/Qwen3-VL-4B-Instruct-8bit", local_dir="./checkpoints")

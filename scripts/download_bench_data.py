"""Pre-download benchmark datasets on login node (has internet).
GPU nodes have no internet, so datasets must be cached beforehand."""

import os

# Ensure we use hf-mirror if HF_ENDPOINT is set
print(f"HF_ENDPOINT={os.environ.get('HF_ENDPOINT', 'not set')}")

# 1. MT-Bench
print("\n>>> Downloading MT-Bench data...")
from sglang.utils import download_and_cache_file

download_and_cache_file(
    "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl",
    filename="mtbench.jsonl",
)
print("MT-Bench: OK")

# 2. GSM8K
print("\n>>> Downloading GSM8K data...")
download_and_cache_file(
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
)
print("GSM8K: OK")

# 3. MATH-500
print("\n>>> Downloading MATH-500 data...")
from datasets import load_dataset

dataset = load_dataset("HuggingFaceH4/MATH-500")
print(f"MATH-500: OK ({len(dataset['test'])} samples)")

print("\nAll benchmark data downloaded!")

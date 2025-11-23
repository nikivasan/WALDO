import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoConfig
from huggingface_hub import HfApi, login
import os

# ============================================================================
# CONFIGURATION - UPDATE THESE PATHS
# ============================================================================
ADAPTER_PATH = "/storage/ice1/5/7/nvasan7/WALDO/finetune/v3/qwen3_gsv_checkpoints/final_model"  # Path to your adapter
BASE_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"  # Base model you finetuned from
OUTPUT_DIR = "/storage/ice1/5/7/nvasan7/WALDO/finetune/v3/hf-local-3coord"  # Local directory for merged model
HF_REPO_NAME = "nikivasan/qwen3vl-geo-coordloss"  # Your new HF repo name

# ============================================================================
# LOGIN TO HUGGINGFACE
# ============================================================================
print("Logging into HuggingFace...")
login(token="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")

# ============================================================================
# LOAD BASE MODEL
# ============================================================================
print(f"\nLoading base model: {BASE_MODEL_ID}")
print("This may take a few minutes...")

base_model = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

print("Base model loaded successfully!")

# ============================================================================
# LOAD ADAPTER AND MERGE
# ============================================================================
print(f"\nLoading adapter from: {ADAPTER_PATH}")

model = PeftModel.from_pretrained(
    base_model, 
    ADAPTER_PATH,
    torch_dtype=torch.bfloat16
)

print("Adapter loaded successfully!")
print("\nMerging adapter weights with base model...")
print("This may take a few minutes...")

merged_model = model.merge_and_unload()

print("Merge completed successfully!")

# ============================================================================
# SAVE MERGED MODEL LOCALLY
# ============================================================================
print(f"\nSaving merged model to: {OUTPUT_DIR}")

os.makedirs(OUTPUT_DIR, exist_ok=True)

merged_model.save_pretrained(
    OUTPUT_DIR, 
    safe_serialization=True,
    max_shard_size="5GB"
)

print("Merged model saved!")

# ============================================================================
# SAVE PROCESSOR/TOKENIZER
# ============================================================================
print("\nSaving processor and tokenizer...")

processor = AutoProcessor.from_pretrained(
    BASE_MODEL_ID,
    trust_remote_code=True
)
processor.save_pretrained(OUTPUT_DIR)

# Also save config
config = AutoConfig.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
config.save_pretrained(OUTPUT_DIR)

print("Processor and tokenizer saved!")

# ============================================================================
# CREATE MINIMAL README
# ============================================================================
print("\nCreating minimal README...")

readme_content = f"""---
license: apache-2.0
base_model: {BASE_MODEL_ID}
tags:
- qwen2-vl
- geolocation
- experimental
---

# Qwen2.5-VL Geolocation (Cross-Entropy Loss)

Experimental fine-tuned version of {BASE_MODEL_ID} for geolocation prediction using CE loss only.

**Note:** This is an intermediate checkpoint, not the final model.
"""

with open(os.path.join(OUTPUT_DIR, "README.md"), "w") as f:
    f.write(readme_content)

print("README.md created!")


# ============================================================================
# CREATE REPOSITORY AND UPLOAD
# ============================================================================
print(f"\nCreating HuggingFace repository: {HF_REPO_NAME}")

api = HfApi()

try:
    api.create_repo(
        repo_id=HF_REPO_NAME,
        repo_type="model",
        exist_ok=True,
        private=False  # Set to True if you want a private repo
    )
    print("Repository created successfully!")
except Exception as e:
    print(f"Repository might already exist: {e}")

# ============================================================================
# UPLOAD MODEL
# ============================================================================
print(f"\nUploading model to HuggingFace...")
print("This may take 10-20 minutes depending on your connection...")

api.upload_folder(
    folder_path=OUTPUT_DIR,
    repo_id=HF_REPO_NAME,
    repo_type="model",
    commit_message="Upload finetuned Qwen2.5-VL geolocation model"
)

print("\n" + "="*70)
print("SUCCESS! Model uploaded to HuggingFace!")
print("="*70)
print(f"\nYour model is available at: https://huggingface.co/{HF_REPO_NAME}")
print("\nYou can now use it with:")
print(f'model = AutoModelForImageTextToText.from_pretrained("{HF_REPO_NAME}")')
print("="*70)

# ============================================================================
# CLEANUP (OPTIONAL)
# ============================================================================
print("\nDo you want to delete the local merged model to save space? (y/n)")
# Uncomment the following lines if you want automatic cleanup
# import shutil
# shutil.rmtree(OUTPUT_DIR)
# print(f"Deleted local directory: {OUTPUT_DIR}")
import os
import time
import json
import faiss
import torch
import zipfile
import random
import numpy as np

from io import BytesIO
from tqdm import tqdm
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import hf_hub_download
from transformers import SiglipVisionModel
from torchvision import transforms

# ============================================
# CONFIG
# ============================================
REPO_ID = "osv5m/osv5m"
ZIP_PREFIX = "images/train"
LOCAL_TMP_DIR = "/storage/home/hcoda1/8/wstevens35/scratch/osv5m/tmp"
OUTPUT_DIR   = "/storage/home/hcoda1/8/wstevens35/scratch/osv5m/faiss_chunks"

NUM_ZIPS     = 98
BATCH_SIZE   = 256
NUM_THREADS  = 8   # parallel decoding


# ============================================
# SETUP
# ============================================
os.makedirs(LOCAL_TMP_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cuda")

# Much faster: FP16 inference
model = SiglipVisionModel.from_pretrained(
    "google/siglip-so400m-patch14-224",
    torch_dtype=torch.float16
).eval().to(device)

# Fast CPU preprocessing
def preprocess(img):
    img = img.resize((224, 224))  # avoid PIL’s slow Resize
    arr = np.asarray(img).astype(np.float32) / 255.
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).permute(2, 0, 1)


# Parallel loader for each image
def load_image_from_zip(zf, name):
    try:
        img_bytes = zf.read(name)
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
        return preprocess(img)
    except:
        return None


# ============================================
# MAIN LOOP — ZIP BY ZIP
# ============================================
for i in range(NUM_ZIPS):

    zip_name = f"{ZIP_PREFIX}/{i:02d}.zip"
    print(f"\n📦 Processing ZIP {zip_name}")

    # -------------------------
    # 1. Download ZIP
    # -------------------------
    t0 = time.time()
    zip_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=zip_name,
        repo_type="dataset",
        local_dir=LOCAL_TMP_DIR
    )
    print(f"✅ Downloaded in {time.time() - t0:.2f}s")

    # Read zip bytes into memory
    with open(zip_path, "rb") as f:
        zip_bytes = BytesIO(f.read())

    # -------------------------
    # 2. Stream & embed
    # -------------------------
    with zipfile.ZipFile(zip_bytes) as zf:
        jpg_files = [f for f in zf.namelist() if f.lower().endswith(".jpg")]
        print(f"📷 Found {len(jpg_files)} images")

        embeddings_accum = []
        metadata_accum   = []

        # iterate in batches
        for start in tqdm(range(0, len(jpg_files), BATCH_SIZE)):
            batch_files = jpg_files[start:start+BATCH_SIZE]

            # ---- parallel decode ----
            with ThreadPoolExecutor(max_workers=NUM_THREADS) as ex:
                decoded = list(ex.map(lambda p: load_image_from_zip(zf, p), batch_files))

            batch_tensors = [d for d in decoded if d is not None]
            if not batch_tensors:
                continue

            # stack + pin + non-blocking transfer
            batch_tensor = torch.stack(batch_tensors).pin_memory().to(device, non_blocking=True)

            # ---- FP16 inference ----
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                emb = model(pixel_values=batch_tensor).pooler_output

            embeddings_accum.append(emb.cpu().numpy())

            # metadata
            for fname in batch_files:
                metadata_accum.append({
                    "image_id": os.path.splitext(os.path.basename(fname))[0],
                    "zip_index": f"{i:02d}",
                    "filename": fname,
                })

    # -------------------------
    # 3. Write FAISS + metadata
    # -------------------------
    print("💾 Saving outputs...")

    E = np.vstack(embeddings_accum).astype("float32")
    index = faiss.IndexFlatL2(E.shape[1])
    index.add(E)

    faiss_path = os.path.join(OUTPUT_DIR, f"osv5m_index_{i:02d}.faiss")
    meta_path  = os.path.join(OUTPUT_DIR, f"osv5m_metadata_{i:02d}.jsonl")

    faiss.write_index(index, faiss_path)

    with open(meta_path, "w") as f:
        for m in metadata_accum:
            f.write(json.dumps(m) + "\n")

    # -------------------------
    # 4. Cleanup ZIP
    # -------------------------
    os.remove(zip_path)
    print(f"🧹 Removed {zip_path}")

print("\n✅ ALL ZIP CHUNKS FINISHED ✅")
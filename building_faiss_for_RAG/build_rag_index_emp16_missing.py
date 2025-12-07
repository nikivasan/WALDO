import os
import json
import random
import torch
import faiss
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import SiglipProcessor, SiglipVisionModel
from filelock import FileLock
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import requests

# === CONFIG ===
ROOT_DIR = "/storage/home/hcoda1/8/wstevens35/scratch/emp16"
URL_CSV = os.path.join(ROOT_DIR, "resources", "mp16_urls.csv")
METADATA_JSONL = os.path.join(ROOT_DIR, "meta_mp16_train.jsonl")
USED_IDS_PATH = os.path.join(ROOT_DIR, "used_ids_emp16.txt")
SHARD_LOCK_PATH = os.path.join(ROOT_DIR, "shard_lock_emp16.txt")

SAVE_DIR = ROOT_DIR
SHARD_SIZE = 500_000
BATCH_SIZE = 64
CHUNK_SIZE = 4096
MAX_WORKERS = 32

MODEL_NAME = "google/siglip-so400m-patch14-224"
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = SiglipProcessor.from_pretrained(MODEL_NAME)
model = SiglipVisionModel.from_pretrained(MODEL_NAME).to(device).eval()

def get_next_shard_number():
    with FileLock(SHARD_LOCK_PATH + ".lock"):
        if not os.path.exists(SHARD_LOCK_PATH):
            with open(SHARD_LOCK_PATH, "w") as f:
                f.write("0")
        with open(SHARD_LOCK_PATH, "r+") as f:
            current = int(f.read())
            next_shard = current + 1
            f.seek(0)
            f.write(str(next_shard))
            f.truncate()
        return current

def load_url_map():
    print("🌐 Loading URL map...")
    df = pd.read_csv(URL_CSV, header=None, names=["id", "url"])
    return dict(zip(df["id"], df["url"]))

def load_metadata():
    print("📖 Loading metadata JSONL...")
    with open(METADATA_JSONL, "r") as f:
        return [json.loads(line.strip()) for line in f]

def load_used_ids():
    if not os.path.exists(USED_IDS_PATH):
        return set()
    with open(USED_IDS_PATH, "r") as f:
        return {line.strip() for line in f}


def download_image_bytes(pid, url):
    try:
        r = requests.get(url, timeout=5)
        r.raise_for_status()
        img = Image.open(BytesIO(r.content)).convert("RGB")
        if img.size[0] < 10 or img.size[1] < 10:
            return pid, None
        return pid, img
    except Exception as e:
        with open("failed_urls.log", "a") as f:
            f.write(f"{pid},{url}\n")
        return pid, None

def embed_batch(image_batch):
    try:
        processed = processor(images=image_batch, return_tensors="pt")
        pixel_values = processed["pixel_values"].to(device)

        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)
        return outputs.pooler_output.cpu().numpy()

    except Exception as e:
        print(f"❌ Embedding error: {e}")
        return np.zeros((len(image_batch), model.config.hidden_size), dtype=np.float32)

def main():
    print("🚀 Starting EMP-16 64-stream shard pipeline...")

    meta = load_metadata()
    url_map = load_url_map()

    with FileLock(USED_IDS_PATH + ".lock"):
        used_ids = load_used_ids()
        print("🗃️ used_ids:", len(used_ids))
        # Load missing IDs
        with open(os.path.join(ROOT_DIR, "new_missing_ids.txt")) as f:
            missing_ids_set = {line.strip() for line in f}
        print("🔢 missing_ids_set:", len(missing_ids_set))
        
        # Subtract used from missing
        missing_ids_unprocessed = missing_ids_set - used_ids
        print("🧮 missing_ids_unprocessed:", len(missing_ids_unprocessed))
        
        # Now filter metadata
        remaining = [m for m in meta if m["id"] in missing_ids_unprocessed]
        
        print(f"🔎 Remaining entries: {len(remaining)}")

        if not remaining:
            print("🚫 No remaining examples. Exiting.")
            return

        random.shuffle(remaining)
        selected = remaining[:SHARD_SIZE]
        print(f"📦 Selected {len(selected)} examples for this shard.")

        # Immediately write selected IDs into used_ids to prevent race conditions
        with open(USED_IDS_PATH, "a") as f:
            for m in selected:
                f.write(m["id"] + "\n")

    final_features = []
    final_metadata = []

    print("🔁 Starting streamed processing...")
    num_chunks = (len(selected) + CHUNK_SIZE - 1) // CHUNK_SIZE

    for chunk_idx in tqdm(range(num_chunks), desc="📦 Chunks", dynamic_ncols=True):
        chunk_start = chunk_idx * CHUNK_SIZE
        chunk = selected[chunk_start:chunk_start + CHUNK_SIZE]

        futures = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for m in chunk:
                url = url_map.get(m["id"])
                if url:
                    futures.append(ex.submit(download_image_bytes, m["id"], url))
            download_results = [f.result() for f in as_completed(futures)]

        imgs = [(pid, img) for pid, img in download_results if img is not None]
        if not imgs:
            continue

        num_batches = (len(imgs) + BATCH_SIZE - 1) // BATCH_SIZE
        for i in range(num_batches):
            batch = imgs[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
            clean_ids, clean_imgs = [], []
            for pid, im in batch:
                if isinstance(im, tuple):
                    if len(im) == 1 and isinstance(im[0], Image.Image):
                        im = im[0]
                    else:
                        continue
                if not isinstance(im, Image.Image):
                    continue
                clean_ids.append(pid)
                clean_imgs.append(im)

            if not clean_imgs:
                continue

            try:
                emb = embed_batch(clean_imgs)
                final_features.extend(emb)
                final_metadata.extend([m for m in chunk if m["id"] in clean_ids])
            except Exception as e:
                print(f"❌ Embedding error: {e}")

        del imgs, download_results, futures

    if not final_features:
        print("❌ No usable images. Exiting.")
        return

    shard_id = get_next_shard_number()
    index_path = os.path.join(SAVE_DIR, f"emp16_faiss_index_shard_{shard_id:05d}.index")
    jsonl_path = os.path.join(SAVE_DIR, f"emp16_metadata_shard_{shard_id:05d}.jsonl")

    print("\n💾 Writing FAISS index...")
    features_np = torch.tensor(final_features).numpy().astype("float32")
    index = faiss.IndexFlatL2(features_np.shape[1])
    index.add(features_np)
    faiss.write_index(index, index_path)

    print("💾 Writing metadata JSONL...")
    with open(jsonl_path, "w") as f:
        for obj in final_metadata:
            f.write(json.dumps(obj) + "\n")

    print(f"\n✅ DONE! Saved:")
    print(f"   🔹 FAISS index:   {index_path}")
    print(f"   🔹 Metadata:      {jsonl_path}")
    print(f"   🔹 Shard ID:      {shard_id}")
    print("🟢 Still safe for parallel jobs (with better dedup lock ✅)")

if __name__=="__main__":
    main()
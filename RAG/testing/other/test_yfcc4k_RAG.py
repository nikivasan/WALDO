from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
import torch
import os
from PIL import Image
import matplotlib.pyplot as plt
from transformers import AutoModelForImageTextToText
import cartopy.crs as ccrs
import pandas as pd
import re
import numpy as np
from torchvision import transforms
from tqdm import tqdm
import random
import time
import psutil

import faiss
import json

from transformers import SiglipImageProcessor, SiglipVisionModel
from tqdm import tqdm

siglip_processor = SiglipImageProcessor.from_pretrained("google/siglip-so400m-patch14-224")
siglip_model = SiglipVisionModel.from_pretrained("google/siglip-so400m-patch14-224").eval().cuda()

siglip_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(siglip_processor.image_mean, siglip_processor.image_std),
])

# Paths / IDs
model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
# Load model & processor
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    device_map="auto",
    dtype=torch.float16
)
model.eval()


def batch_siglip_embeddings(image_paths, batch_size=32):
    all_embeddings = []
    num_images = len(image_paths)

    print(f"📸 Computing SigLIP embeddings for {num_images} images...")

    # tqdm over batches, not images
    for batch_start in tqdm(range(0, num_images, batch_size), desc="SigLIP batches"):
        batch_paths = image_paths[batch_start : batch_start + batch_size]
        batch_images = []

        # Load + transform images
        for path in batch_paths:
            with Image.open(path).convert("RGB") as img:
                tensor = siglip_transform(img)
                batch_images.append(tensor)

        # Stack tensors and push through SigLIP
        batch_tensor = torch.stack(batch_images).cuda()

        with torch.no_grad():
            feats = siglip_model(pixel_values=batch_tensor).pooler_output

        all_embeddings.append(feats.cpu())

    # Concatenate everything
    final_embeds = torch.cat(all_embeddings, dim=0)

    print(f"✅ Finished: computed {final_embeds.shape[0]} embeddings.")
    return final_embeds


def load_yfcc4k_metadata(txt_path):
    metadata = {}
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 14:
                continue  # skip if too short

            photo_id = parts[1].strip()
            try:
                lon = float(parts[12].strip())
                lat = float(parts[13].strip())
            except ValueError:
                continue  # skip if lon/lat malformed

            metadata[f"{photo_id}.jpg"] = {
                "latitude": lat,
                "longitude": lon
            }

    return metadata



def run_geo_vlm_inference_yfcc(image_path, gt_lat, gt_lon, precomputed_feat=None, plotting=False):

    # Load image for display and prompt context
    check_memory(thresh=0.90)
    image = Image.open(image_path).convert("RGB")

    # Use precomputed SigLIP feature if provided, otherwise compute
    if precomputed_feat is not None:
        query_feat = precomputed_feat[np.newaxis, :]  # shape: (1, 1024)
    else:
        image_tensor = siglip_transform(image).unsqueeze(0).to("cuda")
        with torch.no_grad():
            query_feat = siglip_model(pixel_values=image_tensor).pooler_output.cpu().numpy()

    # FAISS search for similar
    # Just get top-K similar (FAISS does this efficiently)
    D_sim, I_sim = index.search(query_feat, 5)
    topk_indices = set(I_sim[0])
    
    # FAISS search for dissimilar (full search fallback)
    # Dissimilar: pick randomly from non-topk indices
    remaining_indices = list(set(range(len(metadata_list))) - topk_indices)
    I_dissim = random.sample(remaining_indices, 5)

    similar_coords = [metadata_list[i] for i in I_sim[0]]
    dissimilar_coords = [metadata_list[i] for i in I_dissim]

    def format_coords(meta_list):
        lines = []
        for m in meta_list:
            try:
                lat = m["latitude"]
                lon = m["longitude"]
                city = m.get("city", "")
                region = m.get("region", "")
                country = m.get("country", "")
                lines.append(f"  - ({lat:.4f}, {lon:.4f}) — {city}, {region}, {country}")
            except (KeyError, TypeError, ValueError):
                lines.append("  - (unknown location)")
        return "\n".join(lines)

    prompt_text = (
        "**Task**: Suppose you are an expert in geo-localization.\n"
        "Analyze the provided image and estimate its geographic location in coordinates.\n" 
        "- **Output Format**: Provide *only* the coordinates, formatted as two floating-point numbers separated by a comma\n" 
        "(e.g., latitude, longitude) or in the form (latitude, longitude).\n"
        "**Do Not Include**: Any additional text, explanations, or information. Do not mention the reference locations in your output.\n"
        "\n**Reference Information**:\n"
        "- **Similar Images Locations**:\n"
        f"{format_coords(similar_coords)}\n"
        "- **Dissimilar Images Locations**:\n"
        f"{format_coords(dissimilar_coords)}\n"
        "\n**Instructions**:\n" 
        "1. Use the information from the similar and dissimilar image locations to inform your estimation.\n"
        "2. Focus solely on providing the most accurate coordinates for the image based on your analysis and the reference data.\n"
    )

    # VLM input
    conversation = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt_text}
        ]
    }]
    
    inputs = processor.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    output_ids = model.generate(**inputs, max_new_tokens=64)
    prompt_input_ids = inputs["input_ids"]
    generated_texts = processor.batch_decode(
        [out_ids[len(inp_ids):] for inp_ids, out_ids in zip(prompt_input_ids, output_ids)],
        skip_special_tokens=True
    )
    output_text = generated_texts[0]
    image.close()

    # Try to extract coordinates
    match = re.search(r"([-+]?\d*\.\d+|\d+)[, ]+([-+]?\d*\.\d+|\d+)", output_text)
    if not match:
        return None

    pred_lat, pred_lon = float(match.group(1)), float(match.group(2))

    # Haversine distance
    R = 6371
    phi1, phi2 = np.radians(gt_lat), np.radians(pred_lat)
    dphi = np.radians(pred_lat - gt_lat)
    dlambda = np.radians(pred_lon - gt_lon)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    distance_km = 2 * R * np.arcsin(np.sqrt(a))
    return distance_km



def vlm_generate_batched(batch_conversations):

    # Tokenize as a batch
    inputs = processor.apply_chat_template(
        batch_conversations,
        tokenize=True,
        add_generation_prompt=True,
        padding=True,
        return_tensors="pt",
        return_dict=True
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Generate in batch
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=64)

    # Decode each
    prompt_input_ids = inputs["input_ids"]
    decoded = processor.batch_decode(
        [out_ids[len(inp_ids):] for inp_ids, out_ids in zip(prompt_input_ids, output_ids)],
        skip_special_tokens=True
    )

    return decoded


def check_memory(thresh=0.9):
    mem = psutil.virtual_memory()
    if mem.percent > thresh * 100:
        print(f"❗ System memory too high ({mem.percent:.1f}%), exiting.")
        exit(1)

def main():
    global index, metadata_list
    
    # Load FAISS index and metadata
    print("📥 Loading merged FAISS index...")
    rag_index_path = "/storage/home/hcoda1/8/wstevens35/scratch/WALDO/final_merged.index"
    index = faiss.read_index(rag_index_path)

    print("📥 Loading merged metadata...")
    rag_jsonl_path = "/storage/home/hcoda1/8/wstevens35/scratch/WALDO/final_merged.jsonl"
    with open(rag_jsonl_path, "r") as f:
        metadata_list = [json.loads(line) for line in f]

    num_bad = sum("latitude" not in m or "longitude" not in m for m in metadata_list)
    print(f"❌ Skipped {num_bad} entries with missing lat/lon")

    # Load YFCC image metadata
    print("📄 Parsing YFCC4k metadata...")
    metadata_map = load_yfcc4k_metadata("/storage/home/hcoda1/8/wstevens35/scratch/yfcc4k.txt")
    yfcc_dir = "/storage/home/hcoda1/8/wstevens35/scratch/yfcc4k"

    # Get valid image paths
    image_paths = sorted([os.path.join(yfcc_dir, f) for f in os.listdir(yfcc_dir) if f.endswith(".jpg")])
    valid_paths, valid_coords, failed = [], [], []
    for path in image_paths:
        fname = os.path.basename(path)
        if fname in metadata_map:
            valid_paths.append(path)
            valid_coords.append(metadata_map[fname])
        else:
            failed.append(fname)

    print(f"🧪 Found {len(valid_paths)} valid YFCC images.")

    check_memory(thresh=0.90)
    # Precompute SigLIP features
    query_feats = batch_siglip_embeddings(valid_paths, batch_size=32).numpy()

    # Run VLM inference
    all_distances = []
    BATCH = 2  # adjust as needed

    batch_conversations, batch_gt, batch_imgs = [], [], []

    for i in tqdm(range(len(valid_paths))):
        try:
            img_path = valid_paths[i]
            gt_lat, gt_lon = valid_coords[i]["latitude"], valid_coords[i]["longitude"]
            feat = query_feats[i]

            # RAG retrieval
            check_memory(thresh=0.90)
            image = Image.open(img_path).convert("RGB")
            query_feat = feat[np.newaxis, :]
            D_sim, I_sim = index.search(query_feat, 5)
            topk_indices = set(I_sim[0])
            remaining = list(set(range(len(metadata_list))) - topk_indices)
            I_dissim = random.sample(remaining, 5)

            similar_coords = [metadata_list[j] for j in I_sim[0]]
            dissimilar_coords = [metadata_list[j] for j in I_dissim]

            def format_coords(meta_list):
                lines = []
                for m in meta_list:
                    try:
                        lat = m["latitude"]
                        lon = m["longitude"]
                        city = m.get("city", "")
                        region = m.get("region", "")
                        country = m.get("country", "")
                        lines.append(f"  - ({lat:.4f}, {lon:.4f}) — {city}, {region}, {country}")
                    except:
                        lines.append("  - (unknown location)")
                return "\n".join(lines)

            prompt_text = (
                "**Task**: Suppose you are an expert in geo-localization.\n"
                "Analyze the provided image and estimate its geographic location.\n"
                "- **Output**: Only coordinates as `lat, lon`.\n"
                "- **References**:\n"
                f"Similar:\n{format_coords(similar_coords)}\n"
                f"Dissimilar:\n{format_coords(dissimilar_coords)}\n"
            )

            batch_conversations.append({
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text}
                ]
            })
            batch_gt.append((gt_lat, gt_lon))
            batch_imgs.append(image)

            if len(batch_conversations) == BATCH or i == len(valid_paths) - 1:
                check_memory(thresh=0.90)
                outputs = vlm_generate_batched(batch_conversations)

                for out_text, (gt_lat, gt_lon) in zip(outputs, batch_gt):
                    match = re.search(r"([-+]?\d*\.\d+|\d+)[, ]+([-+]?\d*\.\d+|\d+)", out_text)
                    if not match:
                        continue
                    pred_lat = float(match.group(1))
                    pred_lon = float(match.group(2))

                    # Haversine distance
                    R = 6371
                    phi1, phi2 = np.radians(gt_lat), np.radians(pred_lat)
                    dphi = np.radians(pred_lat - gt_lat)
                    dlambda = np.radians(pred_lon - gt_lon)
                    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
                    dist = 2 * R * np.arcsin(np.sqrt(a))
                    all_distances.append(dist)

                # Cleanup
                for im in batch_imgs:
                    im.close()
                batch_imgs.clear()
                batch_gt.clear()
                batch_conversations.clear()

        except Exception as e:
            failed.append(valid_paths[i])
            continue

    # Final accuracy summary
    thresholds = {
        "Street (1 km)": 1,
        "City (25 km)": 25,
        "Region (200 km)": 200,
        "Country (750 km)": 750,
        "Continent (2500 km)": 2500
    }

    print("\n📊 Geo-Localization Accuracy:")
    for name, thresh in thresholds.items():
        count = sum(d <= thresh for d in all_distances)
        pct = 100 * count / len(all_distances)
        print(f"- {name}: {pct:.2f}% ({count}/{len(all_distances)})")


if __name__=="__main__":
    main()
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
import torch
import os
from PIL import Image
import matplotlib.pyplot as plt
from transformers import AutoModelForImageTextToText, AutoModel, AutoProcessor
from transformers import AutoImageProcessor, SiglipVisionModel
import torch
import cartopy.crs as ccrs
import pandas as pd
import re
import numpy as np
from torchvision import transforms
from tqdm import tqdm
import faiss
import json
import logging
import sys


# Define transform (same as used for FAISS index)
siglip_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

'''
log_file = "geo_vlm_log.txt"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout)
    ]
)

class StreamToLogger:
    def __init__(self, logger, level=logging.INFO):
        self.logger = logger
        self.level = level
        self.buffer = ''

    def write(self, message):
        for line in message.rstrip().splitlines():
            self.logger.log(self.level, line.rstrip())

    def flush(self):
        pass

sys.stdout = StreamToLogger(logging.getLogger(), logging.INFO)
sys.stderr = StreamToLogger(logging.getLogger(), logging.INFO)
'''


def load_yfcc4k_metadata(txt_path):
    metadata = {}
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 14:
                continue

            photo_id = parts[1].strip()
            try:
                lon = float(parts[12].strip())
                lat = float(parts[13].strip())
            except ValueError:
                continue

            metadata[f"{photo_id}.jpg"] = {
                "latitude": lat,
                "longitude": lon
            }
    return metadata



def run_geo_vlm_inference_yfcc(image_path, gt_lat, gt_lon, VL_model, processor,
                               siglip_model, index, metadata_list, plotting=False):

    image = Image.open(image_path).convert("RGB")
    image_tensor = siglip_transform(image).unsqueeze(0).to("cuda")

    # Compute SigLIP embedding
    with torch.no_grad():
        query_feat = siglip_model(pixel_values=image_tensor).pooler_output.cpu().numpy()

    # ---------------- Cast to float32 for FAISS-GPU ----------------
    query_feat = query_feat.astype(np.float32, copy=False)

    # ---------------- FAST GPU SIMILAR SEARCH ----------------
    D_sim, I_sim = index.search(query_feat, 5)

    # ---------------- BACK TO OLD DISSIMILAR SELECTION ----------------
    neg_query = (-query_feat).astype(np.float32, copy=False)

    # ensure 2D shape
    if neg_query.ndim == 1:
        neg_query = neg_query.reshape(1, -1)

    D_dissim, I_dissim = index.search(neg_query, 5)

    # flatten to list of python ints
    I_dissim = [int(x) for x in I_dissim[0]]
    

    similar_coords = [metadata_list[i] for i in I_sim[0]]
    dissimilar_coords = [metadata_list[i] for i in I_dissim]


    def format_coords(meta_list):
        lines = []
        for m in meta_list:
            city = m.get("city", "")
            region = m.get("region", "")
            country = m.get("country", "")
            lat = m["latitude"]
            lon = m["longitude"]
            lines.append(f"  - ({lat:.4f}, {lon:.4f}) — {city}, {region}, {country}")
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

    # ---------- INTERNVL2 CHAT CALL ----------
    try:
        output_text = VL_model.chat(
            tokenizer=processor,
            image=image,             # raw PIL image
            question=prompt_text          # plain text
        )
    except Exception as e:
        image.close()
        raise e

    image.close()

    match = re.search(r"([-+]?\d*\.\d+|\d+)[, ]+([-+]?\d*\.\d+|\d+)", output_text)
    if not match:
        return None

    pred_lat, pred_lon = float(match.group(1)), float(match.group(2))

    R = 6371
    phi1, phi2 = np.radians(gt_lat), np.radians(pred_lat)
    dphi = np.radians(pred_lat - gt_lat)
    dlambda = np.radians(pred_lon - gt_lon)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    distance_km = 2 * R * np.arcsin(np.sqrt(a))
    return distance_km



def main():

    model_id = "OpenGVLab/InternVL2-8B"
    
    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=True
    )

    VL_model = AutoModel.from_pretrained(
        model_id,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.float16
    )
    VL_model.eval()
    
    faiss_index_path = "/storage/home/hcoda1/8/wstevens35/scratch/WALDO/final_merged.index"
    metadata_path = "/storage/home/hcoda1/8/wstevens35/scratch/WALDO/final_merged.jsonl"

    # ---------------- LOAD CPU INDEX ----------------
    print("📥 Loading FAISS CPU index...")
    cpu_index = faiss.read_index(faiss_index_path)

    # ---------------- NEW: MOVE INDEX TO GPU ----------------
    print("⚡ Moving FAISS index to GPU...")
    res = faiss.StandardGpuResources()
    index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
    print("✅ FAISS-GPU ready.")

    # Load metadata list
    with open(metadata_path, 'r') as f:
        metadata_list = [json.loads(line) for line in f]

    siglip_model_id = "google/siglip-so400m-patch14-224"
    siglip_model = SiglipVisionModel.from_pretrained(siglip_model_id).to("cuda").eval()

    metadata_map = load_yfcc4k_metadata("/storage/home/hcoda1/8/wstevens35/scratch/yfcc4k.txt")

    yfcc_dir = "/storage/home/hcoda1/8/wstevens35/scratch/yfcc4k"
    image_paths = sorted([os.path.join(yfcc_dir, f) for f in os.listdir(yfcc_dir) if f.endswith(".jpg")])

    all_distances = []
    failed = []
    
    print(model_id)

    for path in tqdm(image_paths):
        fname = os.path.basename(path)
        if fname not in metadata_map:
            failed.append(fname)
            continue

        coords = metadata_map[fname]
        lats = coords["latitude"]
        lons = coords["longitude"]

        try:
            dist = run_geo_vlm_inference_yfcc(
                path, lats, lons,
                VL_model, processor,
                siglip_model, index, metadata_list
            )
            if dist is not None:
                all_distances.append(dist)
        except Exception as e:
            print(f"Failed on {fname}: {e}")
            failed.append(fname)

    thresholds = {
        "Street (1 km)": 1,
        "City (25 km)": 25,
        "Region (200 km)": 200,
        "Country (750 km)": 750,
        "Continent (2500 km)": 2500
    }

    print(model_id)
    print("\nGeo-Localization Accuracy:")
    for name, thresh in thresholds.items():
        count = sum(d <= thresh for d in all_distances)
        pct = 100 * count / len(all_distances)
        print(f"- {name}: {pct:.2f}% ({count}/{len(all_distances)})")

        
if __name__ == "__main__":
    main()
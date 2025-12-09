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

    
def init_logging():
    log_file = "/storage/home/hcoda1/8/wstevens35/scratch/WALDO/results/geo_vlm_log.txt"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )

    
# Define transform (same as used for FAISS index)
siglip_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])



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
                               siglip_model, index, metadata_list):

    image = Image.open(image_path).convert("RGB")
    image_tensor = siglip_transform(image).unsqueeze(0).to(0)

    # Compute SigLIP embedding
    with torch.no_grad():
        query_feat = siglip_model(pixel_values=image_tensor).pooler_output.cpu().numpy()

    # ---------------- Cast to float32 for FAISS-GPU ----------------
    query_feat = query_feat.astype(np.float32)

    # ---------------- FAST GPU SIMILAR SEARCH ----------------
    D_sim, I_sim = index.search(query_feat, 16)

    # ---------------- BACK TO OLD DISSIMILAR SELECTION ----------------
    neg_query = (-query_feat).astype(np.float32)

    D_dissim, I_dissim = index.search(neg_query, 16)

    # flatten to list of python ints
    I_dissim = [int(x) for x in I_dissim[0]]
    

    similar_coords = [metadata_list[i] for i in I_sim[0]]
    dissimilar_coords = [metadata_list[i] for i in I_dissim]


    def format_coords(meta_list):
        out = []
        for m in meta_list:
            out.append(f"  - ({m['latitude']:.4f}, {m['longitude']:.4f})")

        return "\n".join(out)

    prompt_text = (
        "**Task**: Suppose you are an expert in geo-localization.\n"
        "Analyze the provided image and estimate its geographic location in coordinates.\n" 
        "- **Output Format**: Provide **only** the coordinates, formatted as two floating-point numbers separated by a comma\n" 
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
    inputs = {k: v.to(0) for k, v in inputs.items()}

    output_ids = VL_model.generate(
        **inputs,
        do_sample=False,
        temperature=0.1,
        top_p=0.1,
        max_new_tokens=512
    )

    prompt_len = inputs["input_ids"].shape[1]
    output_text = processor.decode(output_ids[0][prompt_len:], skip_special_tokens=True)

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



def main_worker(world_size):
    rank = 0
    init_logging()
    logger = logging.getLogger()

    model_id = "Qwen/Qwen2-VL-72B-Instruct"
    #model_id = "Qwen/Qwen2.5-VL-72B-Instruct"
    logger.info(f"Loading model {model_id}...")
    
    processor = AutoProcessor.from_pretrained(model_id)

    VL_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        device_map="auto",
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).eval()
    
    faiss_index_path = "/storage/home/hcoda1/8/wstevens35/scratch/WALDO/final_merged.index"
    metadata_path = "/storage/home/hcoda1/8/wstevens35/scratch/WALDO/final_merged.jsonl"

    # ---------------- LOAD CPU INDEX ----------------
    logger.info("📥 Loading FAISS CPU index...")
    cpu_index = faiss.read_index(faiss_index_path)

    # ---------------- MOVE INDEX TO GPU ----------------
    logger.info("⚡ Moving FAISS index to GPU...")
    gpu_res = faiss.StandardGpuResources()
    index = faiss.index_cpu_to_gpu(gpu_res, rank, cpu_index)
    logger.info("✅ FAISS-GPU ready.")

    # Load metadata list
    logger.info("Loading metadata list...")
    with open(metadata_path, 'r') as f:
        metadata_list = [json.loads(line) for line in f]

    siglip_model_id = "google/siglip-so400m-patch14-224"
    siglip_model = SiglipVisionModel.from_pretrained(siglip_model_id).to(rank).eval()

    metadata_map = load_yfcc4k_metadata("/storage/home/hcoda1/8/wstevens35/scratch/yfcc4k.txt")

    yfcc_dir = "/storage/home/hcoda1/8/wstevens35/scratch/yfcc4k"
    image_paths = sorted([os.path.join(yfcc_dir, f) for f in os.listdir(yfcc_dir) if f.endswith(".jpg")])

    
    logger.info(f"Using {model_id}")
        
    logger.info(f"Processing {len(image_paths)} images")
    
    all_distances, failed = [], []

    for i, path in enumerate(tqdm(image_paths, desc="Inferring")):
        fname = os.path.basename(path)
        if fname not in metadata_map:
            failed.append(fname)
            continue

        coords = metadata_map[fname]
        dist = run_geo_vlm_inference_yfcc(
            path, coords["latitude"], coords["longitude"],
            VL_model, processor,
            siglip_model, index, metadata_list
        )

        if dist is not None:
            all_distances.append(dist)
        
        logging.info(f"Completed iteration {i+1}/{len(image_paths)}")
            
            
    # Save rank results
    out_dir = "/storage/home/hcoda1/8/wstevens35/scratch/WALDO/results"
    os.makedirs(out_dir, exist_ok=True)

    model_name_safe = model_id.replace("/", "_")
    torch.save(all_distances, f"{out_dir}/{model_name_safe}_dist.pt")
    torch.save(failed, f"{out_dir}/{model_name_safe}_failed.pt")
    
    logger.info(f"Saved results.")
    
    '''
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
    '''

        
def main():
    world_size = torch.cuda.device_count()
    main_worker(world_size)

if __name__ == "__main__":
    main()
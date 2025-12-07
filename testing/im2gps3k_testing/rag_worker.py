# rag_worker.py

import os, re, json, faiss, torch, traceback
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers import SiglipVisionModel
from torchvision import transforms

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def run_worker(model_id, name, path_slice, coord_slice, gpu_id, save_dir="./results/"):
    processor = AutoProcessor.from_pretrained(model_id)
    torch.cuda.set_device(gpu_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16
    ).to(f"cuda:{gpu_id}").eval()

    # === Load RAG components ===
    siglip = SiglipVisionModel.from_pretrained("google/siglip-so400m-patch14-224").to(0).eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    
    faiss_index = faiss.read_index("/storage/home/hcoda1/8/wstevens35/scratch/WALDO/final_merged.index")
    gpu_res = faiss.StandardGpuResources()
    faiss_index = faiss.index_cpu_to_gpu(gpu_res, gpu_id, faiss_index)
    
    with open("/storage/home/hcoda1/8/wstevens35/scratch/WALDO/final_merged.jsonl", "r") as f:
        metadata = [json.loads(l) for l in f]

    def get_rag_prompt(image):
        image_tensor = transform(image).unsqueeze(0).to(0)
        with torch.no_grad():
            q_feat = siglip(pixel_values=image_tensor).pooler_output.cpu().numpy().astype(np.float32)
            neg_feat = -q_feat

        _, I_sim = faiss_index.search(q_feat, 16)
        _, I_dis = faiss_index.search(neg_feat, 16)

        def fmt(idx): return "\n".join(
            [f"  - ({metadata[i]['latitude']:.4f}, {metadata[i]['longitude']:.4f})" for i in idx]
        )

        return (
            "**Task**: Suppose you are an expert in geo-localization.\n"
            "Analyze the provided image and estimate its geographic location in coordinates.\n" 
            "- **Output Format**: Provide **only** the coordinates, formatted as two floating-point numbers separated by a comma\n" 
            "(e.g., latitude, longitude) or in the form (latitude, longitude).\n"
            "**Do Not Include**: Any additional text, explanations, or information. Do not mention the reference locations in your output.\n"
            "\n**Reference Information**:\n"
            "- **Similar Images Locations**:\n"
            f"{fmt(I_sim[0])}\n"
            "- **Dissimilar Image Locations**:\n"
            f"{fmt(I_dis[0])}"
            "\n**Instructions**:\n" 
            "1. Use the information from the similar and dissimilar image locations to inform your estimation.\n"
            "2. Focus solely on providing the most accurate coordinates for the image based on your analysis and the reference data.\n"
        )

    all_distances = []
    failed = []

    for i in tqdm(range(len(path_slice)), desc=f"🔁 {name}"):
        path = path_slice[i]
        coord = coord_slice[i]
        fname = os.path.basename(path)

        try:
            image = Image.open(path).convert("RGB")

            rag_prompt = get_rag_prompt(image)
            conversation = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": rag_prompt}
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

            generation_args = {
                "max_new_tokens": 512,
                "temperature": 0.1,
                "top_p": 0.1,
                "do_sample": True,  # needed for top-p + temperature to work
                "eos_token_id": processor.tokenizer.eos_token_id,
                "pad_token_id": processor.tokenizer.pad_token_id,
            }
            output_ids = model.generate(**inputs, **generation_args)


            output_text = processor.batch_decode(
                [output_ids[0][len(inputs["input_ids"][0]):]],
                skip_special_tokens=True
            )[0]

            match = re.search(r"([-+]?\d*\.\d+)[, ]+([-+]?\d*\.\d+)", output_text)
            if match:
                pred_lat = float(match.group(1))
                pred_lon = float(match.group(2))
                gt_lat = coord["latitude"]
                gt_lon = coord["longitude"]
                dist = haversine_distance(gt_lat, gt_lon, pred_lat, pred_lon)
                all_distances.append(dist)
            else:
                failed.append(fname)
        except Exception as e:
            print(f"\n❌ ERROR in worker {name} on {fname}")
            traceback.print_exc()
            failed.append(fname)

    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, f"RAG_{model_id.split('/')[1]}_{name}_distances.json"), "w") as f:
        json.dump(all_distances, f)
    with open(os.path.join(save_dir, f"RAG_{model_id.split('/')[1]}_{name}_failed.json"), "w") as f:
        json.dump(failed, f)

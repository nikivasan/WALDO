import os
import torch.distributed
import torch.multiprocessing

import json
import torch
import numpy as np 
import pandas as pd
from tqdm import tqdm
import gc
from PIL import Image
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from typing import Any, Dict, List
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    TrainingArguments,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    GenerationConfig,
    EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model, TaskType
from qwen_vl_utils import process_vision_info
from transformers import TrainingArguments, EvalPrediction, AutoConfig
from haversine import haversine
import re
from datasets import Dataset as HFDataset
from datasets import load_from_disk



# Cached maps for train and eval sets (This takes 6 minutes if doing it from scratch every time)
# cached_train_path = "/storage/ice1/5/7/nvasan7/WALDO/finetune/v2/cache-data/gsv10k_train_cache_coords"
# cached_eval_path = "/storage/ice1/5/7/nvasan7/WALDO/finetune/v2/cache-data/gsv10k_eval_cache_coords"

# Config
model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
csv_path = "/storage/home/hcoda1/8/wstevens35/GeoRAG/datasets/gsv_10k_localized/gsv_10k_cleaned.csv"
image_dir = "/storage/home/hcoda1/8/wstevens35/scratch/gsv_10k_images/dataset"
save_dir = "/storage/home/hcoda1/8/wstevens35/scratch/qwen2_gsv_checkpoints/run_h200_20251021"
os.makedirs(save_dir, exist_ok=True) 


# Redirect pringint to a log file
import sys
from datetime import datetime
log_path = f"{save_dir}/training_log.txt"
original_stdout = sys.stdout
sys.stdout = open(log_path, "w")
sys.stderr = sys.stdout

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# open hugging face
#from huggingface_hub import login
#login(
#    token=os.environ["HUGGINGFACE_HUB_TOKEN"]
#)



SYSTEM_PROMPT = (
    """
    You are an expert in image geolocation. Your task is to analyze images and predict the GPS coordinates (latitude, longitude) of where the image was taken.
    Base your geolocation on visual clues such as architecture style and building materials, vegetation and climate indicators, road signs, license plates, and language on signage.
    However, you must ONLY output the structured format. Do NOT provide explanations, reasoning, or descriptions.
    """
    
)

USER_PROMPT = (
    """
    Analyze this image and provide ONLY the GPS coordinates in this exact format: (latitude, longitude)

    Examples:
    (48.856614, 2.352222)
    (35.661777, 139.704051)
    (-33.865143, 151.209900)

    Now provide only the coordinates for this image with no additional text."""
)


# Load processor
logger.info("Loading processor...")
processor = AutoProcessor.from_pretrained(model_id, use_fast=False)

# Data split
logger.info("Reading CSV...")
df = pd.read_csv(csv_path)
df["image_path"] = df["img_idx"].apply(lambda x: os.path.join(image_dir, f"{x}.png"))
logger.info(f"Loaded {len(df)} examples.")

def split_curriculum(df):
    def split_sub(df_sub):
        train, temp = train_test_split(df_sub, test_size=0.2, random_state=42)
        eval, test = train_test_split(temp, test_size=0.5, random_state=42)
        return train, eval, test

    dfs = []
    for level in ["easy", "medium", "hard"]:
        sub = df[df["locatability_value"] == level]
        dfs.append(split_sub(sub))
    train = pd.concat([x[0] for x in dfs])
    eval = pd.concat([x[1] for x in dfs])
    test = pd.concat([x[2] for x in dfs])
    return train.reset_index(drop=True), eval.reset_index(drop=True), test.reset_index(drop=True)

train_df, eval_df, test_df = split_curriculum(df)

# # Custom PyTorch Dataset
class GeolocDataset(Dataset):
    def __init__(self, dataframe, processor):
        self.df = dataframe.reset_index(drop=True)
        self.processor = processor
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row['image_path']).convert("RGB")
        target = f"({row['latitude']:.6f}, {row['longitude']:.6f})"
        
        conversation = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": USER_PROMPT}
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": target}]
            }
        ]
        
        text_prompt = self.processor.apply_chat_template(
            conversation, 
            tokenize=False, 
            add_generation_prompt=False
        )
        
        image_inputs, _ = process_vision_info(conversation)
        
        model_inputs = self.processor(
            text=text_prompt,
            images=image_inputs,
            return_tensors="pt",
            padding=True
        )
        
        labels = model_inputs["input_ids"].clone().squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        
        image_tokens = [151652, 151653, 151655]
        for image_token_id in image_tokens:
            labels[labels == image_token_id] = -100
        
        assistant_start_text = self.processor.apply_chat_template(
            conversation[:2],
            tokenize=False,
            add_generation_prompt=True
        )
        assistant_start_tokens = self.processor.tokenizer(
            assistant_start_text,
            return_tensors="pt"
        )["input_ids"].squeeze(0)
        
        prompt_len = len(assistant_start_tokens)
        labels[:prompt_len] = -100
        
        return {
            "input_ids": model_inputs["input_ids"].squeeze(0),
            "attention_mask": model_inputs["attention_mask"].squeeze(0),
            "pixel_values": model_inputs["pixel_values"].squeeze(0),
            "image_grid_thw": model_inputs["image_grid_thw"].squeeze(0),
            "labels": labels,
            # Keep metadata for evaluation
            "latitude": row['latitude'],
            "longitude": row['longitude'],
            "image_path": row['image_path'],
            "locatability_value": row['locatability_value']
        }
    
logger.info("Creating PyTorch datasets...")
train_dataset = GeolocDataset(train_df, processor)
eval_dataset = GeolocDataset(eval_df, processor)
logger.info(f"Train dataset size: {len(train_dataset)}")
logger.info(f"Eval dataset size: {len(eval_dataset)}")


@dataclass
class GeolocDataCollator:
    """Custom collator that handles metadata fields and padding"""
    processor: Any
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Extract all the tensors
        input_ids = [f["input_ids"] for f in features]
        attention_masks = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]
        pixel_values = [f["pixel_values"] for f in features]
        image_grid_thw = [f["image_grid_thw"] for f in features]
        
        # Find max length
        max_length = max(len(ids) for ids in input_ids)
        
        # Pad sequences
        pad_token_id = self.processor.tokenizer.pad_token_id
        
        padded_input_ids = []
        padded_attention_masks = []
        padded_labels = []
        
        for i in range(len(input_ids)):
            padding_length = max_length - len(input_ids[i])
            
            # Pad input_ids
            padded_input_ids.append(torch.cat([
                input_ids[i],
                torch.full((padding_length,), pad_token_id, dtype=input_ids[i].dtype)
            ]))
            
            # Pad attention_mask
            padded_attention_masks.append(torch.cat([
                attention_masks[i],
                torch.zeros(padding_length, dtype=attention_masks[i].dtype)
            ]))
            
            # Pad labels
            padded_labels.append(torch.cat([
                labels[i],
                torch.full((padding_length,), -100, dtype=labels[i].dtype)
            ]))
        
        # Stack everything
        return {
            "input_ids": torch.stack(padded_input_ids),
            "attention_mask": torch.stack(padded_attention_masks),
            "labels": torch.stack(padded_labels),
            "pixel_values": torch.stack(pixel_values),
            "image_grid_thw": torch.stack(image_grid_thw)
        }

data_collator = GeolocDataCollator(processor)

# Then in compute_metrics, do actual generation
def compute_metrics(pred):
    """Generate coordinates and compute haversine distance metrics."""
    logger.info(">>> compute_metrics triggered <<<")
    eval_dataset = trainer.eval_dataset

    max_samples = min(100, len(eval_dataset))

    distances = []
    successful_parses = 0

    trainer.model.eval()

    for idx in tqdm(range(max_samples), desc="Computing metrics"):
        if idx % 50 == 0:
            torch.cuda.empty_cache()
            gc.collect()
            logger.info(f"Processed {idx}/{len(eval_dataset)} samples")

        try:
            sample = eval_dataset[idx]
            with Image.open(sample['image_path']).convert("RGB") as image:
                conversation = [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                    {"role": "user", "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": USER_PROMPT}
                    ]}
                ]
                text_input = processor.apply_chat_template(
                    conversation, tokenize=False, add_generation_prompt=True
                )
                image_inputs, _ = process_vision_info(conversation)
                inputs = processor(
                    text=[text_input],
                    images=image_inputs,
                    return_tensors="pt"
                ).to("cuda" if torch.cuda.is_available() else "cpu")

            try:
                with torch.no_grad():
                    generated_ids = trainer.model.generate(
                        **inputs,
                        max_new_tokens=30,
                        do_sample=False,
                        use_cache=False
                    )
                    output_text = processor.batch_decode(
                        generated_ids[:, inputs["input_ids"].shape[1]:],
                        skip_special_tokens=True
                    )[0]
            except Exception as e:
                logger.error(f"Sample {idx} failed during generation: {e}")
                distances.append(9999)
                continue

            torch.cuda.empty_cache()
            gc.collect()

            coord_pattern = r'\(?\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)?'
            match = re.search(coord_pattern, output_text)

            if match:
                pred_lat, pred_lon = float(match.group(1)), float(match.group(2))
                true_lat, true_lon = sample['latitude'], sample['longitude']

                pred_lat = max(-90, min(90, pred_lat))
                pred_lon = max(-180, min(180, pred_lon))

                dist = haversine((pred_lat, pred_lon), (true_lat, true_lon))
                distances.append(dist)
                successful_parses += 1

                if idx < 3:
                    logger.info(f"Sample {idx}: Predicted ({pred_lat:.6f}, {pred_lon:.6f}) | "
                                f"True ({true_lat:.6f}, {true_lon:.6f}) | Distance: {dist:.2f} km")
            else:
                logger.warning(f"Sample {idx}: Failed to parse coordinates from: {output_text}")
                distances.append(9999)

        except Exception as e:
            logger.error(f"Sample {idx} failed: {e}")
            distances.append(9999)

        del inputs, image_inputs, generated_ids
        torch.cuda.empty_cache()
        gc.collect()

    if not distances:
        return {"error": 1.0}

    sorted_distances = sorted(distances)
    valid_distances = [d for d in distances if d < 9999]

    metrics = {
        "eval_avg_dist_km": sum(distances) / len(distances),
        "eval_median_dist_km": sorted_distances[len(sorted_distances) // 2],
        "eval_successful_parses": successful_parses / len(distances),
    }

    if valid_distances:
        metrics["eval_avg_valid_dist_km"] = sum(valid_distances) / len(valid_distances)
        metrics["eval_median_valid_dist_km"] = sorted(valid_distances)[len(valid_distances) // 2]

    logger.info(f"Evaluation metrics: {metrics}")
    return metrics

# Implement debugging tool to print outputs
class DebugCallback(TrainerCallback):
    def __init__(self, freq=100, eval_idx=[0, 1, 2], max_new_tokens=30):
        self.freq = freq
        self.eval_idx = eval_idx
        self.max_new_tokens = max_new_tokens

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.freq == 0:
            model = kwargs['model']
            
            for idx in self.eval_idx:
                # Get first eval sample from original dataframe
                sample = trainer.eval_dataset[idx]
                
                # Reconstruct the input (same as preprocessing)
                image = Image.open(sample['image_path']).convert("RGB")
                conversation = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": SYSTEM_PROMPT}]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": USER_PROMPT}
                        ]
                    }
                ]
                
                # Prepare inputs for generation
                text_prompt = processor.apply_chat_template(
                    conversation, tokenize=False, add_generation_prompt=True
                )
                image_inputs, _ = process_vision_info(conversation)
                inputs = processor(
                    text=text_prompt,
                    images=image_inputs,
                    return_tensors="pt",
                    padding=True
                )
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                
                model.eval()
                with torch.no_grad():
                    generated_ids = model.generate(**inputs, max_new_tokens=self.max_new_tokens)
                    input_length = inputs['input_ids'].shape[1]
                    generated_only = generated_ids[0][input_length:]
                    pred_text = processor.tokenizer.decode(generated_only, skip_special_tokens=True)
                model.train()
                
                expected = f"({sample['latitude']:.6f}, {sample['longitude']:.6f})"
                true_lat, true_lon = sample['latitude'], sample['longitude']

                # Parse predicted coordinates and calculate distance
                coord_pattern = r'\(?\s*([-+]?\d*\.\d+|\d+)\s*,\s*([-+]?\d*\.\d+|\d+)\s*\)?'
                match = re.search(coord_pattern, pred_text)
                
                if match:
                    pred_lat, pred_lon = float(match.group(1)), float(match.group(2))
                    pred_lat = max(-90, min(90, pred_lat))
                    pred_lon = max(-180, min(180, pred_lon))
                    distance_km = haversine((pred_lat, pred_lon), (true_lat, true_lon))
                    distance_str = f"{distance_km:.2f} km"
                else:
                    distance_str = "PARSE FAILED"
                
                logger.info(f"\n{'='*70}")
                logger.info(f"Step {state.global_step} - Prediction Sample (eval_idx={idx})")
                logger.info(f"{'='*70}")
                logger.info(f"Expected:  {expected}")
                logger.info(f"Predicted: {pred_text}")
                logger.info(f"Distance:  {distance_str}")
                logger.info(f"{'='*70}\n")

class MemoryClearCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, **kwargs):
        """Clear GPU cache before evaluation"""
        torch.cuda.empty_cache()
        gc.collect()
    
    def on_prediction_step(self, args, state, control, **kwargs):
        """Clear cache every N steps during evaluation"""
        if state.global_step % 50 == 0:
            torch.cuda.empty_cache()

# Load model with bnb + LoRA
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, 
    bnb_4bit_use_double_quant=True, 
    bnb_4bit_compute_dtype=torch.bfloat16
)

# generation config
generation_config = GenerationConfig(
    max_new_tokens=30,
    num_beams=1,
    do_sample=False, 
    temperature=0.7
)

peft_config = LoraConfig(
    r=32,
    lora_alpha=64, 
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",  
        "gate_proj", "up_proj", "down_proj"     
    ],
    lora_dropout=0.08,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)


logger.info("Loading config...")
config = AutoConfig.from_pretrained(model_id)

logger.info("Loading pretrained weights across GPUs...")

# Determine local rank so each torchrun process loads model to its GPU
local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("LOCAL_RANK", 0)))
# Ensure the correct CUDA device is selected for this process
if torch.cuda.is_available():
    torch.cuda.set_device(local_rank)
    device_str = f"cuda:{local_rank}"
else:
    device_str = "cpu"
    
    
logger.info(f"Loading model on device {device_str} (local_rank={local_rank})")

# Load model directly onto this process's GPU using device_map
# bitsandbytes quantization_config already present (bnb_config)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    dtype=torch.bfloat16,   # prefer `torch_dtype` here with bnb
    low_cpu_mem_usage=True,
    device_map={"": device_str},  # place entire model on this process GPU
)
logger.info("Model loaded on device; attaching PEFT/LoRA next.")
# Attach LoRA/PEFT adapter after model is on device
model = get_peft_model(model, peft_config)
model.generation_config = generation_config



# Training arguments
training_args = TrainingArguments(
    output_dir=save_dir,
    per_device_train_batch_size=8,     
    per_device_eval_batch_size=64,      
    eval_accumulation_steps=1,         
    gradient_accumulation_steps=2,     
    num_train_epochs=3,
    learning_rate=3e-5,
    lr_scheduler_type="cosine",
    warmup_steps=100,
    logging_steps=50,
    weight_decay = 0.01,
    save_strategy="epoch",
    eval_strategy="no",
    bf16=True,           
    fp16=False,
    prediction_loss_only=True,
    ddp_find_unused_parameters=False,
    save_total_limit=2,
    remove_unused_columns=False,
    report_to="none",
    dataloader_pin_memory=False,
    dataloader_num_workers=0,
    #hub_model_id="nikivasan/qwen2_gsv_coords_only"
)

# implement trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=None,
    eval_dataset=None,
    compute_metrics=compute_metrics,
    tokenizer=processor.tokenizer,
    data_collator=data_collator
)

# add callbacks
trainer.add_callback(DebugCallback(freq=100, eval_idx=[0, 10, 25]))
trainer.add_callback(MemoryClearCallback())

#### FOR TESTING ONLY - downsample ####
# train_dataset_small = train_dataset.select(range(100))  # Just 100 samples
# eval_dataset_small = eval_dataset.select(range(5))     # Just 5 samples
# difficulty_levels = ["easy"]
# train_dfs = {
#     l: train_dataset_small.filter(lambda x: x['locatability_value'] == l) 
#     for l in difficulty_levels
# }
# eval_dfs = {
#     l: eval_dataset_small.filter(lambda x: x['locatability_value'] == l) 
#     for l in difficulty_levels
# }

# create progressive curriculum
difficulty_levels = ["easy", "medium", "hard"]
train_dfs = {
    l: train_df[train_df['locatability_value'] == l]
    for l in difficulty_levels
}
eval_dfs = {
    l: eval_df[eval_df['locatability_value'] == l]
    for l in difficulty_levels
}

# Add this before training loop to inspect training targets
# print("Sample training targets:")
# for i in range(5):
#     sample = train_dataset[i]
#     tokens = sample['labels']
#     # Decode to see what the model is supposed to learn
#     target_text = processor.tokenizer.decode(tokens[tokens != -100])
#     print(f"Sample {i}: {target_text}")

# training loop
for i, level in enumerate(difficulty_levels):
    # get training datasets
    # curr_train = concatenate(train_dfs, [level])
    # curr_eval = concatenate(eval_dfs, difficulty_levels[:i+1])
    curr_train_df = train_dfs[level]
    cumulative_eval_df = pd.concat([eval_dfs[l] for l in difficulty_levels[:i+1]])
    
    curr_train = GeolocDataset(curr_train_df, processor)
    curr_eval = GeolocDataset(cumulative_eval_df, processor)


    # clear gpu cache
    torch.cuda.empty_cache()
    import gc 
    gc.collect()

    # train
    logger.info(f"Local rank: {training_args.local_rank}, World size: {torch.distributed.get_world_size()}")
    logger.info(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Training Stage {level} with {len(curr_train)} samples, evaluating on {difficulty_levels[:i+1]}")
    trainer.train_dataset = curr_train
    trainer.eval_dataset = curr_eval
    trainer.args.logging_strategy = "epoch"
    trainer.train()


    # validation metrics
    logger.info(f"Evaluating {level} stage...")
    try:
        output = trainer.predict(eval_dataset)
        logger.info(f"Prediction output fields: {output}")
        
        if trainer.compute_metrics is not None:
            metrics = trainer.compute_metrics(EvalPrediction(
                predictions=output.predictions,
                label_ids=output.label_ids
            ))
            logger.info(f"Stage {level} metrics: {metrics}")
        else:
            logger.warning("compute_metrics is None, skipping metrics calculation.")
            
    except RuntimeError as e:
        logger.error(f"Evaluation failed: {e}")
        logger.info("Continuing without metrics...")

    # save model
    trainer.save_model(os.path.join(save_dir, f"{level}_checkpoint"))
    logger.info(f"Model saved to {os.path.join(save_dir, f'{level}_checkpoint')}")

    #try:
    #    trainer.push_to_hub(commit_message=f"Checkpoint after training stage {level}")
    #except Exception as e:
    #    logger.warning(f"Failed to push to hub: {e}")
    
torch.distributed.destroy_process_group()

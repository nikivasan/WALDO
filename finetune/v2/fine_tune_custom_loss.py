# fine_tune_custom_loss.py
import os, sys, gc, logging, re
from datetime import datetime
from datetime import timedelta
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from tqdm import tqdm
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType
from qwen_vl_utils import process_vision_info

# Prompts
SYSTEM_PROMPT = """You are an expert at predicting geographic coordinates of images. Your goal is to analyze the image and respond with only a latitude/longitude pair in decimal degrees."""

USER_PROMPT = """Where was this image taken? Please provide only the GPS coordinates in this format: (latitude, longitude) Do not write anything else — just output the coordinates in the given format."""

# Paths and Setup
model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
csv_path = "/storage/home/hcoda1/8/wstevens35/GeoRAG/datasets/gsv_10k_localized/gsv_10k_cleaned.csv"
image_dir = "/storage/home/hcoda1/8/wstevens35/scratch/gsv_10k_images/dataset"
save_dir = "/storage/home/hcoda1/8/wstevens35/scratch/qwen2_gsv_checkpoints/run_h200_20251023_customloss"
os.makedirs(save_dir, exist_ok=True)

log_path = f"{save_dir}/training_log.txt"
sys.stdout = open(log_path, "w")
sys.stderr = sys.stdout
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info("Loading processor...")
processor = AutoProcessor.from_pretrained(model_id, use_fast=False)

logger.info("Reading CSV...")
df = pd.read_csv(csv_path)
df["image_path"] = df["img_idx"].apply(lambda x: os.path.join(image_dir, f"{x}.png"))
logger.info(f"Loaded {len(df)} samples.")


def split_curriculum(df):
    def split_sub(sub):
        train, temp = train_test_split(sub, test_size=0.2, random_state=42)
        eval, test = train_test_split(temp, test_size=0.5, random_state=42)
        return train, eval, test

    dfs = [split_sub(df[df["locatability_value"] == level]) for level in ["easy", "medium", "hard"]]
    train = pd.concat([x[0] for x in dfs])
    eval = pd.concat([x[1] for x in dfs])
    test = pd.concat([x[2] for x in dfs])
    return train.reset_index(drop=True), eval.reset_index(drop=True), test.reset_index(drop=True)

train_df, eval_df, test_df = split_curriculum(df)


class GeoCoordTextDataset(Dataset):
    def __init__(self, dataframe, processor):
        self.df = dataframe.reset_index(drop=True)
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")

        conv = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": USER_PROMPT}
            ]},
        ]

        full_text = f"({row['latitude']:.6f}, {row['longitude']:.6f})"
        model_input = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(conv)

        model_inputs = processor(
            text=model_input,
            images=image_inputs,
            text_target=full_text,
            return_tensors="pt",
            padding=True,
        )
        return {k: v.squeeze(0) for k, v in model_inputs.items()}


@dataclass
class GeoTextCollator:
    processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Separate text & vision components
        input_ids = [f["input_ids"] for f in features]
        attention_mask = [f["attention_mask"] for f in features]
        pixel_values = [f["pixel_values"] for f in features]
        image_grid_thw = [f["image_grid_thw"] for f in features]
        labels = [f["labels"] for f in features]

        # Determine max text length for padding
        max_len = max(len(x) for x in input_ids)
        pad_token_id = self.processor.tokenizer.pad_token_id or 0

        def pad_seq(seq, pad_value):
            pad_len = max_len - len(seq)
            if pad_len > 0:
                seq = torch.cat([seq, torch.full((pad_len,), pad_value, dtype=seq.dtype)])
            return seq

        input_ids = torch.stack([pad_seq(x, pad_token_id) for x in input_ids])
        attention_mask = torch.stack([pad_seq(x, 0) for x in attention_mask])
        labels = torch.stack([pad_seq(x, -100) for x in labels])

        # Stack vision tensors
        pixel_values = torch.stack(pixel_values)
        image_grid_thw = torch.stack(image_grid_thw)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }


class WeightedTokenLossTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            labels=inputs["labels"]
        )

        logits = outputs.logits  # [B, T, V]
        labels = inputs["labels"]

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Get per-token weights
        weights = self.build_token_weights(shift_labels).to(logits.device)

        # Print token weights for debug
        #if self.state.global_step % 50 == 0:
        #    print("Token weight samples:")
        #    for idx in range(min(2, labels.shape[0])):  # only print 2 examples
        #        toks = self.processing_class.tokenizer.convert_ids_to_tokens(labels[idx])
        #        wts = weights[idx].tolist()
        #        print(list(zip(toks, wts)))
        

        # Weighted token-level cross-entropy
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        weighted_loss = (loss * weights.view(-1)).sum() / weights.gt(0).sum()


        # Visualze some sample predictions to make sure its working
        with torch.no_grad():
            base_model = model.module if hasattr(model, "module") else model
            preds = base_model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                pixel_values=inputs["pixel_values"],
                image_grid_thw=inputs["image_grid_thw"],
                max_new_tokens=32,
            )
            input_ids = inputs["input_ids"]
            pred_texts = self.processing_class.batch_decode(
                [p[len(inp):] for inp, p in zip(input_ids, preds)],
                skip_special_tokens=True
            )
            label_texts = []
            for label_ids in inputs["labels"]:
                label_ids = [tid for tid in label_ids if tid != -100]
                text = self.processing_class.decode(label_ids, skip_special_tokens=True)
                label_texts.append(text)
            for i in range(len(pred_texts)):
                logger.info(f"[Sample {i}] GT: {label_texts[i]} | Pred: {pred_texts[i]}")

        return (weighted_loss, outputs) if return_outputs else weighted_loss


    def build_token_weights(self, labels: torch.Tensor) -> torch.Tensor:
        weights = torch.ones_like(labels, dtype=torch.float)
        convert_id = self.processing_class.tokenizer.convert_ids_to_tokens

        # Parse label tokens to assign weights
        for i in range(labels.shape[0]):
            for j in range(labels.shape[1]):
                token_id = labels[i, j].item()
                if token_id == -100:
                    weights[i, j] = 0.0
                    continue

                tok = convert_id(token_id)

                # Ignore formatting symbols
                if tok in ["(", ")", ","]:
                    weights[i, j] = 0.0
                    continue

                # Big penalty for wrong hemisphere
                if tok == "-":
                    weights[i, j] = 5.0
                    continue

                # Float tokens
                if re.match(r"^-?\d+\.\d+$", tok):
                    number = tok.lstrip("-")
                    int_part, dec_part = number.split(".")

                    # Integer digits (high weighting, but caring about digits differently)
                    for k, _ in enumerate(int_part):
                        decay = min(0.2 * k, 0.8)
                        weights[i, j] = max(weights[i, j], 3.5 * (1 - decay))

                    # Decimal digits (special weighting to care more about tenths than hundreds)
                    for k, _ in enumerate(dec_part):
                        if k == 0:
                            weight = 2.5
                        elif k == 1:
                            weight = 1.5
                        elif k == 2:
                            weight = 1.0
                        else:
                            weight = 0.5
                        weights[i, j] = max(weights[i, j], weight)
                else:
                    # Lower weight for any other token
                    weights[i, j] = 0.5

        return weights

    def evaluate(self, eval_dataset=None, **kwargs):
        results = super().evaluate(eval_dataset=eval_dataset, **kwargs)
        logger.info("Evaluating Haversine distance and thresholds...")
        model = self.model
        model.eval()
        device = next(model.parameters()).device
        loader = torch.utils.data.DataLoader(eval_dataset or self.eval_dataset, batch_size=8, collate_fn=self.data_collator)

        coords_pred, coords_gt = [], []
        for batch in tqdm(loader, desc="Eval Haversine"):
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.no_grad():
                eos_id = self.processing_class.tokenizer.convert_tokens_to_ids(")")
                base_model = model.module if hasattr(model, "module") else model
                gen = base_model.generate(**inputs, max_new_tokens=32, eos_token_id=eos_id)
                outputs = self.processing_class.batch_decode(gen, skip_special_tokens=True)

            for i, text in enumerate(outputs):
                match = re.search(r"\(([-\d\.]+),\s*([-\d\.]+)\)", text)
                if match:
                    lat, lon = float(match.group(1)), float(match.group(2))
                    coords_pred.append((lat, lon))
                    label_ids = batch["labels"][i]
                    label_ids = [token_id for token_id in label_ids if token_id != -100 and token_id is not None]
                    tgt_text = self.processing_class.decode(label_ids, skip_special_tokens=True)
                    m2 = re.search(r"\(([-\d\.]+),\s*([-\d\.]+)\)", tgt_text)
                    if m2:
                        coords_gt.append((float(m2.group(1)), float(m2.group(2))))

        dists = [haversine(p, t) for p, t in zip(coords_pred, coords_gt)]
        metrics = {
            "eval_avg_dist_km": sum(dists)/len(dists),
            "eval_median_dist_km": sorted(dists)[len(dists)//2],
        }
        for k in [1, 25, 200, 750, 2500]:
            metrics[f"pct_within_{k}km"] = sum(d <= k for d in dists) / len(dists)
            
        logger.info(f"Evaluation metrics: {metrics}")
        results.update(metrics)
        return results


def haversine(p1, p2):
    from math import radians, sin, cos, sqrt, atan2
    lat1, lon1 = map(radians, p1)
    lat2, lon2 = map(radians, p2)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 6371 * 2 * atan2(sqrt(a), sqrt(1 - a))


# Load model
bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(local_rank)

# Initialize DDP group with timeout
if torch.cuda.device_count() > 1 and dist.is_available():
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(seconds=180)
    )

device_map = {"": f"cuda:{local_rank}"} if torch.cuda.is_available() else "auto"
logger.info("Loading model...")
base_model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    quantization_config=bnb_cfg,
    device_map=device_map,
    dtype=torch.bfloat16,
)

peft_cfg = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    lora_dropout=0.08,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(base_model, peft_cfg)

train_dataset = GeoCoordTextDataset(train_df, processor)
eval_dataset = GeoCoordTextDataset(eval_df, processor)
collator = GeoTextCollator(processor)

args = TrainingArguments(
    output_dir=save_dir,
    gradient_accumulation_steps=2,
    num_train_epochs=8,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=32,
    learning_rate=3e-5,
    bf16=True,
    logging_steps=50,
    save_total_limit=2,
    report_to="none",
    ddp_find_unused_parameters=False,
    remove_unused_columns=False,
)

trainer = WeightedTokenLossTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=collator,
    processing_class=processor,
)

logger.info(f"Starting fine-tuning at {datetime.now()}")

# Curriculum Training Loop
difficulty_levels = ["easy", "medium", "hard"]
train_dfs = {l: train_df[train_df["locatability_value"] == l] for l in difficulty_levels}
eval_dfs = {l: eval_df[eval_df["locatability_value"] == l] for l in difficulty_levels}

for i, level in enumerate(difficulty_levels):
    logger.info(f"Starting stage: {level}")

    # Get current train and cumulative eval
    curr_train_df = train_dfs[level].reset_index(drop=True)
    cumulative_eval_df = pd.concat([eval_dfs[l] for l in difficulty_levels[:i+1]]).reset_index(drop=True)

    # Prepare datasets
    curr_train = GeoCoordTextDataset(curr_train_df, processor)
    curr_eval = GeoCoordTextDataset(cumulative_eval_df, processor)

    # Replace datasets in trainer
    trainer.train_dataset = curr_train
    trainer.eval_dataset = curr_eval

    # Free memory
    torch.cuda.empty_cache()
    gc.collect()

    logger.info(f"Training on {len(curr_train)} samples ({level}), evaluating on {len(curr_eval)}")

    # Train on this curriculum level
    trainer.train(resume_from_checkpoint=None)

    # Evaluate and save checkpoint
    logger.info(f"Evaluating {level} stage...")
    metrics = trainer.evaluate()
    logger.info(f"Stage {level} evaluation metrics:\n{metrics}")

    stage_ckpt_path = os.path.join(save_dir, f"{level}_checkpoint")
    trainer.save_model(stage_ckpt_path)
    logger.info(f"Checkpoint saved to: {stage_ckpt_path}")


logger.info("Training complete.")

trainer.save_model(os.path.join(save_dir, "final_model"))
logger.info(f"Model saved to {save_dir}/final_model")

torch.distributed.destroy_process_group()

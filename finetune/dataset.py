import os
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import json
import logging
from qwen_vl_utils import process_vision_info


# Get logger for this module
logger = logging.getLogger(__name__)

class GeolocationDataset(Dataset):
    """
    Dataset for geolocation fine-tuning with Qwen2.5-VL.
    
    Expected CSV columns:
    - img_idx: Image index/filename
    - latitude, longitude: Ground truth coordinates
    - continent, country, state_province: Geographic hierarchy
    - town: Optional town name
    - locatability_score: Visual locatability score
    
    Output format: JSON dictionary for structured comparison
    {
        "continent": "North America",
        "country": "USA",
        "state": "Texas",
        "coordinates": {"lat": 30.2672, "lon": -97.7431}
    }
    """
    
    def __init__(self, df, processor, split="train", 
                 data_dir="/home/hice1/nvasan7/.cache/kagglehub/datasets/paulchambaz/google-street-view/versions/1/dataset"):
        """
        Args:
            df: DataFrame with image metadata
            processor: Qwen2VLProcessor for tokenization
            split: "train" or "val"
            data_dir: Directory containing images (default: your cluster path)
        """
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.split = split
        
        # Verify data directory exists
        if not self.data_dir.exists():
            raise ValueError(f"Data directory not found: {self.data_dir}")
        
        # Verify required columns
        required_cols = ['img_idx', 'latitude', 'longitude', 'country', 
                        'state_province', 'town', 'continent', 'locatability_score']
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        #Reduce image resolution → fewer vision tokens
        if hasattr(processor, "image_processor"):
            processor.image_processor.size = {"shortest_edge": 336}
            processor.image_processor.crop_size = {"height": 336, "width": 336}
            if hasattr(processor.image_processor, "image_grid_pinpoints"):
                processor.image_processor.image_grid_pinpoints = None
            logger.info("Image processor resized: 336x336")
        
        
        logger.info(f"[{split.upper()}] Dataset initialized with {len(self.df)} samples")
        logger.info(f"[{split.upper()}] Loading images from: {self.data_dir}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        Returns a dictionary with:
        - image: PIL Image
        - input_text: Prompt for the model
        - target_dict: Expected output as Python dict (for structured comparison)
        - target_json: Expected output as JSON string (for training)
        - metadata: Additional info for evaluation
        """
        row = self.df.iloc[idx]
        
        # Load image - try multiple possible paths
        img_idx = int(row['img_idx'])
        image = self._load_image(img_idx)
        
        # Construct target as dictionary
        target_dict = self._format_target_dict(row)
        
        # Convert to JSON string for training
        target_json = json.dumps(target_dict, ensure_ascii=False)
        
        # Construct input prompt
        input_text = self._format_prompt()
        
        # Prepare metadata for evaluation
        metadata = {
            'img_idx': img_idx,
            'latitude': float(row['latitude']),
            'longitude': float(row['longitude']),
            'continent': str(row['continent']),
            'country': str(row['country']),
            'state_province': str(row['state_province']),
            'town': str(row.get('town', '')),
            'locatability_score': float(row['locatability_score']),
            'locatability_value': str(row.get('locatability_value', ''))
        }
        
        return {
            'image': image,# input image
            'input_text': input_text, # input prompt
            'target_dict': target_dict, # csv row as dict for eval
            'target_json': target_json, # csv row as json for training
            'metadata': metadata # additional info for eval
        }
    
    def _load_image(self, img_idx):
        """
        Load image with fallback to multiple extensions and error handling.
        """
        # Try common image extensions
        for ext in ['.jpg', '.png', '.jpeg', '.JPG', '.PNG', '.JPEG']:
            img_path = self.data_dir / f"{img_idx}{ext}"
            if img_path.exists():
                try:
                    image = Image.open(img_path).convert('RGB')
                    return image
                except Exception as e:
                    logger.warning(f"Error loading image {img_path}: {e}")
                    continue
        
        # If all attempts fail, create a blank placeholder
        logger.warning(f"Could not find image for idx {img_idx}. Using blank placeholder.")
        return Image.new('RGB', (224, 224), color='gray')
    
    def _format_prompt(self):
        """
        Create the input prompt for the model.
        Instructs model to output JSON format for structured parsing.
        """
        prompt = (
            "Analyze this street view image and identify its geographic location. "
            "Output your answer as a JSON object with the following structure:\n"
            "{\n"
            '  "continent": "continent name",\n'
            '  "country": "country name",\n'
            '  "state": "state/province name",\n'
            '  "town": "town name",\n'
            '  "coordinates": {"lat": <latitude>, "lon": <longitude>}\n'
            "}\n"
            "Additional Notes:\n"
            "* Provide only the JSON object, no additional text.\n"
            "* If unsure about any field, use null for that value.\n"
            "* The coordinates should be in decimal degrees format and the names should be in English."
        )
        return prompt
    
    def _format_target_dict(self, row):
        """
        Format the target output as a Python dictionary.
        This enables direct comparison and easier metric calculation.
        """
        return {
            "continent": str(row['continent']),
            "country": str(row['country']),
            "state": str(row['state_province']),
            "town": str(row['town']) if pd.notna(row['town']) else None,
            "coordinates": {
                "lat": float(row['latitude']),
                "lon": float(row['longitude'])
            }
        }
    
    def _format_target_json(self, target_dict):
        """
        Convert target dict to JSON string for training.
        """
        return json.dumps(target_dict, ensure_ascii=False)

def collate_fn(batch, processor):
    """Memory-optimized collate function with truncation and resolution control."""
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    from torch.nn.utils.rnn import pad_sequence

    images = [b["image"] for b in batch]
    inputs = [b["input_text"] for b in batch]
    targets = [b["target_json"] for b in batch]
    dicts = [b["target_dict"] for b in batch]
    meta = [b["metadata"] for b in batch]

    input_ids_list, attn_mask_list, label_list, pix_list, grid_list = [], [], [], [], []

    for img, prompt, target in zip(images, inputs, targets):
        msg = [{"role": "user", "content": [{"type": "image", "image": img},
                                            {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(msg)

        # Truncate prompt length to control memory
        enc_prompt = processor(
            text=[text], images=image_inputs,
            truncation=True, max_length=384,
            padding=False, return_tensors="pt"
        )
        enc_target = processor.tokenizer(
            target, add_special_tokens=False,
            truncation=True, max_length=96,
            return_tensors="pt"
        )

        input_ids, attn = enc_prompt["input_ids"][0], enc_prompt["attention_mask"][0]
        target_ids = enc_target["input_ids"][0]
        eos = processor.tokenizer.eos_token_id
        target_ids = torch.cat([target_ids, torch.tensor([eos])])

        full_input = torch.cat([input_ids, target_ids])
        full_mask = torch.cat([attn, torch.ones(len(target_ids), dtype=torch.long)])
        full_labels = torch.cat([torch.full((len(input_ids),), -100, dtype=torch.long),
                                 target_ids.clone()])

        input_ids_list.append(full_input)
        attn_mask_list.append(full_mask)
        label_list.append(full_labels)

        if "pixel_values" in enc_prompt:
            pix_list.append(enc_prompt["pixel_values"][0])
        if "image_grid_thw" in enc_prompt:
            grid_list.append(enc_prompt["image_grid_thw"][0])

    input_ids_pad = pad_sequence(input_ids_list, batch_first=True,
                                 padding_value=processor.tokenizer.pad_token_id)
    attn_pad = pad_sequence(attn_mask_list, batch_first=True, padding_value=0)
    labels_pad = pad_sequence(label_list, batch_first=True, padding_value=-100)
    pixel_values = torch.stack(pix_list) if pix_list else None
    image_grid_thw = torch.stack(grid_list) if grid_list else None

    return {
        "input_ids": input_ids_pad,
        "attention_mask": attn_pad,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "labels": labels_pad,
        "target_dicts": dicts,
        "target_jsons": targets,
        "metadata": meta,
    }

# def collate_fn(batch, processor):
#     """
#     Custom collate function for batching Qwen2.5-VL inputs.
#     Uses the official qwen_vl_utils.process_vision_info for proper image handling.
    
#     CRITICAL: Process each sample individually BEFORE padding to avoid padding in the middle.
    
#     Args:
#         batch: List of samples from GeolocationDataset
#         processor: AutoProcessor
    
#     Returns:
#         Dictionary with batched tensors, target dicts, and metadata
#     """
#     # Ensure tokenizer has a pad token (set once, no-op if already set)
#     if processor.tokenizer.pad_token_id is None:
#         processor.tokenizer.pad_token = processor.tokenizer.eos_token
#         logger.warning("Tokenizer had no pad_token, set to eos_token")
    
#     images = [item['image'] for item in batch]
#     input_texts = [item['input_text'] for item in batch]
#     target_jsons = [item['target_json'] for item in batch]
#     target_dicts = [item['target_dict'] for item in batch]
#     metadata = [item['metadata'] for item in batch]
    
#     # Prepare messages in the format expected by Qwen2.5-VL
#     messages_list = []
#     for image, input_text in zip(images, input_texts):
#         messages = [
#             {
#                 "role": "user",
#                 "content": [
#                     {"type": "image", "image": image},
#                     {"type": "text", "text": input_text}
#                 ]
#             }
#         ]
#         messages_list.append(messages)
    
#     # Process each sample individually to avoid padding issues
#     input_ids_list = []
#     attention_mask_list = []
#     labels_list = []
#     pixel_values_list = []
#     image_grid_thw_list = []
    
#     for i, messages in enumerate(messages_list):
#         # Apply chat template
#         text = processor.apply_chat_template(
#             messages, 
#             tokenize=False, 
#             add_generation_prompt=True
#         )
        
#         # Use process_vision_info to extract images
#         image_inputs, _ = process_vision_info(messages)
        
#         # Process this single sample WITHOUT padding
#         processor_kwargs = {
#             "text": [text],
#             "images": image_inputs,
#             "return_tensors": "pt",
#             "padding": False 
#         }
        
#         sample_inputs = processor(**processor_kwargs)
        
#         # Process target for this sample
#         target_encoding = processor.tokenizer(
#             target_jsons[i],
#             add_special_tokens=False,
#             return_tensors="pt",
#             max_length=100
#         )
        
#         # Get sequences (remove batch dimension since we're processing one at a time)
#         input_ids = sample_inputs['input_ids'][0]  # Shape: [seq_len]
#         attention_mask = sample_inputs['attention_mask'][0]
#         target_ids = target_encoding['input_ids'][0]
        
#         # Add EOS token to target
#         eos_token_id = processor.tokenizer.eos_token_id
#         target_ids = torch.cat([target_ids, torch.tensor([eos_token_id])])
        
#         # Concatenate: [input] + [target] (no padding in between!)
#         full_input_ids = torch.cat([input_ids, target_ids])
#         full_attention_mask = torch.cat([
#             attention_mask, 
#             torch.ones(len(target_ids), dtype=torch.long)
#         ])
        
#         # Create labels: -100 for input (ignored in loss), actual tokens for target
#         input_labels = torch.full((len(input_ids),), -100, dtype=torch.long)
#         target_labels = target_ids.clone()
#         full_labels = torch.cat([input_labels, target_labels])
        
#         # Collect for batch
#         input_ids_list.append(full_input_ids)
#         attention_mask_list.append(full_attention_mask)
#         labels_list.append(full_labels)
        
#         # Collect vision inputs
#         if 'pixel_values' in sample_inputs:
#             pixel_values_list.append(sample_inputs['pixel_values'][0])
#         if 'image_grid_thw' in sample_inputs:
#             image_grid_thw_list.append(sample_inputs['image_grid_thw'][0])
    
#     # NOW pad the complete sequences (padding only at the end)
#     from torch.nn.utils.rnn import pad_sequence
    
#     input_ids_padded = pad_sequence(
#         input_ids_list, 
#         batch_first=True, 
#         padding_value=processor.tokenizer.pad_token_id
#     )
#     attention_mask_padded = pad_sequence(
#         attention_mask_list, 
#         batch_first=True, 
#         padding_value=0
#     )
#     labels_padded = pad_sequence(
#         labels_list, 
#         batch_first=True, 
#         padding_value=-100  # Padding ignored in loss
#     )
    
#     # Stack vision inputs
#     pixel_values = torch.stack(pixel_values_list) if pixel_values_list else None
#     image_grid_thw = torch.stack(image_grid_thw_list) if image_grid_thw_list else None
    
#     # Return CPU tensors (Lightning will move to device automatically)
#     return {
#         'input_ids': input_ids_padded,
#         'attention_mask': attention_mask_padded,
#         'pixel_values': pixel_values,
#         'image_grid_thw': image_grid_thw,
#         'labels': labels_padded,
#         'target_dicts': target_dicts,
#         'target_jsons': target_jsons,
#         'metadata': metadata
#     }

def create_val_split(df, args):
    """
    Create a fixed validation split that will be consistent across all curriculum stages.
    
    Args:
        df: Full dataset DataFrame
        args: Training arguments
    
    Returns:
        train_df, val_df (both DataFrames)
    """
    # Shuffle with fixed seed for reproducibility
    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    
    val_size = int(len(df) * args.val_split)
    val_df = df[:val_size]
    train_df = df[val_size:]
    
    logger.info("\n" + "="*80)
    logger.info("FIXED VALIDATION SPLIT CREATED")
    logger.info("="*80)
    logger.info(f"Total samples: {len(df)}")
    logger.info(f"Train samples: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    logger.info(f"Val samples: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    logger.info("Validation set will remain FIXED across all curriculum stages")
    logger.info("="*80 + "\n")
    
    return train_df, val_df


def create_train_loader(train_df, processor, args):
    """
    Create ONLY a training dataloader from a given DataFrame.
    Used for curriculum learning where train set changes but val set stays fixed.
    
    Args:
        train_df: Training DataFrame (potentially filtered by curriculum stage)
        processor: Qwen2VLProcessor
        args: Training arguments
    
    Returns:
        train_loader
    """
    from functools import partial
    
    train_dataset = GeolocationDataset(train_df, processor, split="train")
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=partial(collate_fn, processor=processor),
        pin_memory=True,
        drop_last=True  # Drop incomplete batches for stable training
    )
    
    logger.info(f"Train loader created: {len(train_df)} samples, {len(train_loader)} batches")
    
    return train_loader


def create_val_loader(val_df, processor, args):
    """
    Create ONLY a validation dataloader from a given DataFrame.
    This will be created once and reused across all curriculum stages.
    
    Args:
        val_df: Validation DataFrame (fixed, never changes)
        processor: Qwen2VLProcessor
        args: Training arguments
    
    Returns:
        val_loader
    """
    from functools import partial
    
    val_dataset = GeolocationDataset(val_df, processor, split="val")
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=partial(collate_fn, processor=processor),
        pin_memory=True
    )
    
    logger.info(f"Val loader created: {len(val_df)} samples, {len(val_loader)} batches")
    
    return val_loader


def create_dataloaders(df, processor, args):
    """
    Legacy function for backward compatibility.
    Creates both train and val loaders from full dataset.
    
    For curriculum learning, use create_val_split() + create_train_loader() instead.
    
    Args:
        df: Full dataset DataFrame
        processor: Qwen2VLProcessor
        args: Training arguments
    
    Returns:
        train_loader, val_loader
    """
    train_df, val_df = create_val_split(df, args)
    
    train_loader = create_train_loader(train_df, processor, args)
    val_loader = create_val_loader(val_df, processor, args)
    
    return train_loader, val_loader
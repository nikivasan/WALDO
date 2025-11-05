import os
from torch.utils.data import Dataset
from PIL import Image
from qwen_vl_utils import process_vision_info

from utils import SYSTEM_PROMPT, USER_PROMPT


class GeoCoordTextDataset(Dataset):
    """
    Dataset for geolocation fine-tuning with Qwen2.5-VL.
    
    Each sample contains:
    - An image from Google Street View
    - Ground truth GPS coordinates (latitude, longitude)
    """
    
    def __init__(self, dataframe, processor):
        """
        Args:
            dataframe: pandas DataFrame with columns 'image_path', 'latitude', 'longitude'
            processor: Qwen2.5-VL processor for image and text processing
        """
        self.df = dataframe.reset_index(drop=True)
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")

        # Create conversation format
        conv = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": USER_PROMPT}
            ]},
        ]

        # Format target as (lat, lon) with 6 decimal places
        full_text = f"({row['latitude']:.6f}, {row['longitude']:.6f})"
        
        # Process conversation into model inputs
        model_input = self.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(conv)

        model_inputs = self.processor(
            text=model_input,
            images=image_inputs,
            text_target=full_text,
            return_tensors="pt",
            padding=True,
        )
        
        return {k: v.squeeze(0) for k, v in model_inputs.items()}
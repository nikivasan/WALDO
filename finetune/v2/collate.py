from dataclasses import dataclass
from typing import Any, Dict, List
import torch


@dataclass
class GeoTextCollator:
    """
    Collator for batching vision-language samples.
    
    Handles padding for:
    - Text sequences (input_ids, attention_mask, labels)
    - Vision tensors (pixel_values, image_grid_thw)
    """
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

        # Pad text sequences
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
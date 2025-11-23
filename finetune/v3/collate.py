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
        coord_spans = torch.stack([f["coord_span"] for f in features])

        # Determine max text length for padding
        pad_token_id = self.processor.tokenizer.pad_token_id 

        def pad_seq(x, pad_value):
            maxlen = max(t.size(0) for t in x)
            out = []
            for t in x:
                if t.size(0) < maxlen:
                    pad = t.new_full((maxlen - t.size(0),), pad_value)
                    out.append(torch.cat([t, pad], dim=0))
                else:
                    out.append(t)
            return torch.stack(out)

        # Pad text sequences
        input_ids = pad_seq(input_ids, pad_token_id)
        attention_mask = pad_seq(attention_mask, 0)
        labels = pad_seq(labels, -100)

        # Stack vision tensors
        pixel_values = torch.stack(pixel_values)
        image_grid_thw = torch.stack(image_grid_thw)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "coord_spans": coord_spans
        }
import gc
import re
import logging
import torch
from PIL import Image
import matplotlib.pyplot as plt
from transformers import TrainerCallback
from qwen_vl_utils import process_vision_info

from utils import SYSTEM_PROMPT, USER_PROMPT, haversine

logger = logging.getLogger(__name__)


class DebugCallback(TrainerCallback):
    """
    Callback to periodically test model predictions during training.
    
    Generates predictions on fixed eval samples and logs:
    - Expected coordinates
    - Predicted coordinates
    - Distance error in km
    """
    
    def __init__(self, eval_df, processor, freq=100, eval_idx=[0, 1, 2], max_new_tokens=30):
        """
        Args:
            eval_df: DataFrame containing evaluation samples
            processor: Qwen processor for text and image processing
            freq: Frequency (in steps) to run debug predictions
            eval_idx: List of sample indices to test
            max_new_tokens: Maximum tokens to generate
        """
        self.freq = freq
        self.eval_idx = eval_idx
        self.max_new_tokens = max_new_tokens
        self.eval_df = eval_df  
        self.processor = processor

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.freq == 0:
            model = kwargs['model']
            
            for idx in self.eval_idx:
                row = self.eval_df.iloc[idx]
                
                # Prepare conversation
                image = Image.open(row['image_path']).convert("RGB")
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
                text_prompt = self.processor.apply_chat_template(
                    conversation, tokenize=False, add_generation_prompt=True
                )
                image_inputs, _ = process_vision_info(conversation)
                inputs = self.processor(
                    text=text_prompt,
                    images=image_inputs,
                    return_tensors="pt",
                    padding=True
                )
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                
                # Generate prediction
                model.eval()
                with torch.no_grad():
                    generated_ids = model.generate(**inputs, max_new_tokens=self.max_new_tokens)
                    # generated_ids = model.generate(
                    #         **inputs, 
                    #         max_new_tokens=self.max_new_tokens,
                    #         pad_token_id=self.processor.tokenizer.pad_token_id,  # Add this
                    #         eos_token_id=self.processor.tokenizer.eos_token_id,  # Use tokenizer's EOS
                    #         do_sample=False,  # Use greedy for debugging (more stable)
                    #     )
                    input_length = inputs['input_ids'].shape[1]
                    generated_only = generated_ids[0][input_length:]
                    pred_text = self.processor.tokenizer.decode(generated_only, skip_special_tokens=True)
                model.train()
                
                # Ground truth
                expected = f"({row['latitude']:.6f}, {row['longitude']:.6f})"
                true_lat, true_lon = row['latitude'], row['longitude']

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
                logger.info(f"Step {state.global_step} - Prediction Sample (eval_idx={idx}) - {row['locatability_value']}")
                logger.info(f"{'='*70}")
                logger.info(f"Expected:  {expected}")
                logger.info(f"Predicted: {pred_text}")
                logger.info(f"Distance:  {distance_str}")
                logger.info(f"{'='*70}\n")


class TrainingLossPrinterCallback(TrainerCallback):
    """
    Callback to print training loss at each logging step.
    """
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and "loss" in logs:
            print(f"[Training step {state.global_step}] Training loss: {logs['loss']:.4f}")


class MemoryClearCallback(TrainerCallback):
    """
    Callback to clear GPU cache periodically to prevent OOM errors.
    """
    
    def on_evaluate(self, args, state, control, **kwargs):
        """Clear GPU cache before evaluation"""
        torch.cuda.empty_cache()
        gc.collect()
    
    def on_prediction_step(self, args, state, control, **kwargs):
        """Clear cache every N steps during evaluation"""
        if state.global_step % 50 == 0:
            torch.cuda.empty_cache()

class LossTrackerCallback(TrainerCallback):
    def __init__(self):
        self.losses = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and "loss" in logs:
            self.losses.append(logs["loss"])

    def save_and_plot(self, output_path="loss_curve.png"):
        plt.figure(figsize=(10, 6))
        plt.plot(self.losses, label="Training Loss")
        plt.xlabel("Steps")
        plt.ylabel("Loss")
        plt.title("Training Loss Over Time")
        plt.grid(True)
        plt.legend()
        plt.savefig(output_path)
        print(f"Saved loss plot to {output_path}")

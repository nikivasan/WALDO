import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Trainer
import re
from tqdm import tqdm
import logging

from utils import haversine

logger = logging.getLogger(__name__)

def extract_coordinates_from_text(text):
    """Extract (lat, lon) from text like '(35.0672, -7.4198)' or '35.0672, -7.4198'"""
    pattern = r'\(?([+-]?\d+\.?\d*)\s*,\s*([+-]?\d+\.?\d*)\)?'
    match = re.search(pattern, text)
    if match:
        return float(match.group(1)), float(match.group(2))
    return None, None

# ============================================================================
# Haversine Scaled Loss Trainer
# ============================================================================

class HaversineScaledCETrainer(Trainer):
    def __init__(self, *args, temperature=300.0, base_weight=0.5, alpha=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.temperature = temperature
        self.base_weight = base_weight
        self.alpha = alpha
        self._debug_step = 0

    def compute_loss(self, model, inputs, return_outputs=False):
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            labels=inputs["labels"]
        )
        
        logits = outputs.logits
        labels = inputs["labels"]
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        batch_size, seq_len, vocab_size = shift_logits.shape
        ce_loss = F.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            reduction='none',
            ignore_index=-100
        ).view(batch_size, seq_len)

        # Parse predicted & target coordinates
        pred_lats, pred_lons, target_lats, target_lons = [], [], [], []
        pred_token_ids = torch.argmax(shift_logits, dim=-1)

        for i in range(batch_size):
            pred_text = self.processing_class.tokenizer.decode(pred_token_ids[i], skip_special_tokens=True)
            tgt_ids = labels[i][labels[i] != -100]
            tgt_text = self.processing_class.tokenizer.decode(tgt_ids, skip_special_tokens=True)
            pred = extract_coordinates_from_text(pred_text)
            target = extract_coordinates_from_text(tgt_text)
            pred_lats.append(pred[0] or 0.0)
            pred_lons.append(pred[1] or 0.0)
            target_lats.append(target[0] or 0.0)
            target_lons.append(target[1] or 0.0)

        distances = torch.tensor([
            haversine((target_lats[i], target_lons[i]), (pred_lats[i], pred_lons[i]))
            for i in range(batch_size)
        ], device=logits.device, dtype=torch.float32)

        # Stability-aware inverse weighting
        distance_weights = 1 / (1 + distances / self.temperature)
        token_weights = self.base_weight + (1 - self.base_weight) * distance_weights.unsqueeze(1)

        # Apply weights
        mask = (shift_labels != -100).float()
        weighted_loss = (ce_loss * token_weights * mask).sum() / mask.sum()

        return (weighted_loss, outputs) if return_outputs else weighted_loss


# ============================================================================
# Haversine-Weighted Trainer
# ============================================================================

class HaversineWeightedTrainer(Trainer):
    """
    Custom Trainer using haversine-distance-weighted CE loss.
    
    Args:
        temperature: Controls sensitivity (default=100 km)
        base_weight: Minimum weight (default=0.1)
        alpha: Weighted vs standard CE blend (default=0.7)
    """
    
    def __init__(self, *args, temperature=100.0, base_weight=0.1, alpha=0.7, **kwargs):
        super().__init__(*args, **kwargs)
        self.temperature = temperature
        self.base_weight = base_weight
        self.alpha = alpha
        self._debug_step = 0
        
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute haversine-weighted cross-entropy loss."""
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            labels=inputs["labels"]
        )
    
        logits = outputs.logits
        labels = inputs["labels"]  # Keep original for target parsing
    
        # Shifted for causal LM
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        batch_size, seq_len, vocab_size = shift_logits.shape
        
        # Parse target coordinates from ORIGINAL (unshifted) labels
        target_lats, target_lons = [], []
        for i in range(batch_size):
            valid_tokens = labels[i][labels[i] != -100]  # Use original labels
            text = self.processing_class.tokenizer.decode(valid_tokens, skip_special_tokens=True)
            lat, lon = extract_coordinates_from_text(text)
            
            if lat is None or lon is None:
                logger.warning(f"Failed to parse target from: {text[:50]}...")
                lat, lon = 0.0, 0.0
                
            target_lats.append(lat)
            target_lons.append(lon)
        
        target_lats = torch.tensor(target_lats, device=logits.device, dtype=torch.float32)
        target_lons = torch.tensor(target_lons, device=logits.device, dtype=torch.float32)
        
        # Compute per-token CE loss on shifted labels
        ce_loss = F.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            reduction='none',
            ignore_index=-100
        ).view(batch_size, seq_len)
        
        # Get predicted coordinates from shifted predictions
        with torch.no_grad():
            pred_token_ids = torch.argmax(shift_logits, dim=-1)
            
            pred_lats, pred_lons = [], []
            for i in range(batch_size):
                pred_text = self.processing_class.tokenizer.decode(pred_token_ids[i], skip_special_tokens=True)
                lat, lon = extract_coordinates_from_text(pred_text)
                
                if lat is None or lon is None:
                    # Malformed prediction
                    lat, lon = 0.0, 0.0
                    
                pred_lats.append(lat)
                pred_lons.append(lon)
            
            # Compute haversine distances
            distances = torch.tensor([
                haversine((target_lats[i].item(), target_lons[i].item()),
                         (pred_lats[i], pred_lons[i]))
                for i in range(batch_size)
            ], device=logits.device, dtype=torch.float32)
        
        # Convert distances to weights
        # distance_weights = torch.exp(distances / self.temperature)
        log_weights = distances / self.temperature
        log_weights = torch.clamp(log_weights, max=5.0)  
        distance_weights = torch.exp(log_weights)
        distance_weights = distance_weights.unsqueeze(1)

        token_weights = self.base_weight + (1 - self.base_weight) * distance_weights
        
        # Apply weights
        mask = (shift_labels != -100).float()
        weighted_ce_loss = ce_loss * token_weights * mask
        
        num_valid_tokens = mask.sum()
        
        # Debug logging every 10 steps
        self._debug_step += 1
        if self._debug_step % 10 == 0:
            logger.info(f"[LOSS DEBUG] Step {self._debug_step}")
            logger.info(f"  Valid tokens: {num_valid_tokens.item()}")
            logger.info(f"  CE loss range: [{ce_loss[mask.bool()].min().item():.4f}, {ce_loss[mask.bool()].max().item():.4f}]")
            logger.info(f"  Distances: {distances.tolist()}")
            logger.info(f"  Weights: {token_weights.squeeze().tolist()}")
            logger.info(f"  Target coords: {list(zip(target_lats.tolist(), target_lons.tolist()))}")
            logger.info(f"  Pred coords: {list(zip(pred_lats, pred_lons))}")
        
        # Handle edge case: no valid tokens
        if num_valid_tokens == 0:
            logger.error("No valid tokens in batch! Returning small constant loss.")
            dummy_loss = torch.tensor(1.0, device=logits.device, requires_grad=True)
            return (dummy_loss, outputs) if return_outputs else dummy_loss
        
        weighted_loss = weighted_ce_loss.sum() / num_valid_tokens
        standard_ce_loss = (ce_loss * mask).sum() / num_valid_tokens
        
        final_loss = self.alpha * weighted_loss + (1 - self.alpha) * standard_ce_loss
        
        # Sanity check
        if torch.isnan(final_loss) or torch.isinf(final_loss):
            logger.error(f"Invalid loss detected! NaN or Inf. Returning fallback.")
            final_loss = standard_ce_loss
        
        return (final_loss, outputs) if return_outputs else final_loss

    def evaluate(self, eval_dataset=None, **kwargs):
        """Run evaluation with geolocation metrics."""
        from tqdm import tqdm
        
        results = super().evaluate(eval_dataset=eval_dataset, **kwargs)
        logger.info("Evaluating Haversine distance and thresholds...")
        
        model = self.model
        model.eval()
        device = next(model.parameters()).device
        loader = torch.utils.data.DataLoader(
            eval_dataset or self.eval_dataset, 
            batch_size=8, 
            collate_fn=self.data_collator
        )

        coords_pred, coords_gt = [], []
        for batch in tqdm(loader, desc="Eval Haversine"):
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            
            try:
                with torch.no_grad():
                    # Fix for CUDA assert: use proper token IDs
                    base_model = model.module if hasattr(model, "module") else model
                    gen = base_model.generate(
                        **inputs, 
                        max_new_tokens=32,
                        pad_token_id=self.processing_class.tokenizer.pad_token_id,
                        eos_token_id=self.processing_class.tokenizer.eos_token_id,
                        do_sample=False,  # Greedy for stability
                    )
                    outputs = self.processing_class.batch_decode(gen, skip_special_tokens=True)
            except RuntimeError as e:
                logger.error(f"Generation failed during eval: {e}")
                continue

            for i, text in enumerate(outputs):
                match = re.search(r"\(([-\d\.]+),\s*([-\d\.]+)\)", text)
                if match:
                    coords_pred.append((float(match.group(1)), float(match.group(2))))
                    
                    label_ids = [tid for tid in batch["labels"][i] if tid != -100 and tid is not None]
                    tgt_text = self.processing_class.decode(label_ids, skip_special_tokens=True)
                    m2 = re.search(r"\(([-\d\.]+),\s*([-\d\.]+)\)", tgt_text)
                    if m2:
                        coords_gt.append((float(m2.group(1)), float(m2.group(2))))

        if len(coords_pred) == 0:
            logger.warning("No valid predictions during evaluation!")
            return results
            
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


# ============================================================================
# Weighted Token Loss Trainer
# ============================================================================
class WeightedTokenLossTrainer(Trainer):
    """
    Custom Trainer that applies position-weighted loss for coordinate prediction.
    
    Assigns higher weights to:
    - More significant digits (tens place > ones place)
    - Integer part > decimal part
    """
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute weighted cross-entropy loss for coordinate tokens.
        """
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            labels=inputs["labels"]
        )
    
        logits = outputs.logits  # [B, T, V]
        labels = inputs["labels"]
    
        # Shifted for causal LM
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
    
        # Weighted token-level loss
        weights = self.build_token_weights(shift_labels).to(logits.device)
    
        # Compute per-token loss (no reduction)
        ce_loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        per_token_loss = ce_loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )
    
        # Weighted normalization: sum over valid tokens only
        weighted_loss = (per_token_loss * weights.view(-1)).sum() / weights.sum().clamp(min=1e-8)
        
        return (weighted_loss, outputs) if return_outputs else weighted_loss

    def build_token_weights(self, labels: torch.Tensor) -> torch.Tensor:
        """
        Build position-based weights for each token in the labels.
        
        Weight scheme:
        - Formatting tokens (parentheses, commas): 0.0
        - Non-numeric tokens: 0.5
        - Numeric digits: weighted by position (10^n for integer part, 10^-n for decimal)
        
        Args:
            labels: Tensor of label token IDs [batch_size, seq_len]
        
        Returns:
            Tensor of weights [batch_size, seq_len]
        """
        weights = torch.ones_like(labels, dtype=torch.float)
        convert_id = self.processing_class.tokenizer.convert_ids_to_tokens
    
        for i in range(labels.shape[0]):
            tokens = [convert_id(tid.item()) if tid.item() != -100 else None for tid in labels[i]]
            weights[i] = 0.5  # base weight for non-numeric tokens
    
            j = 0
            while j < len(tokens):
                tok = tokens[j]
    
                # Skip padding/masked tokens
                if tok is None:
                    weights[i, j] = 0.0
                    j += 1
                    continue
    
                # Skip formatting tokens
                if tok in ["(", ")", ","]:
                    weights[i, j] = 0.0
                    j += 1
                    continue
    
                # Detect a number
                if tok == "-" or tok.isdigit():
                    start = j
                    end = j
                    while end < len(tokens) and tokens[end] and (tokens[end].isdigit() or tokens[end] in [".", "-"]):
                        end += 1
    
                    num_slice = tokens[start:end]
                    num_str = "".join([t for t in num_slice if t is not None and t not in [",", "(", ")", " "]])
                    try:
                        float_val = float(num_str)
                        abs_val_str = str(abs(float_val))
    
                        # Split digits before and after decimal
                        if "." in abs_val_str:
                            int_part, dec_part = abs_val_str.split(".")
                        else:
                            int_part, dec_part = abs_val_str, ""
    
                        # Calculate weights: higher weight for more significant digits
                        digit_weights = []
                        for idx, d in enumerate(int_part[::-1]):  # reverse to order by ones, tens, hundreds
                            digit_weights.append(10 ** (len(int_part) - idx))
                        for idx, d in enumerate(dec_part):
                            digit_weights.append(10 ** -(idx + 1))
    
                        # Apply to token slice
                        pos = 0
                        for k in range(start, end):
                            t = tokens[k]
                            if t is None or not t.isdigit():
                                weights[i, k] = 0.0 if t == "." else weights[i, k]
                                continue
                            if pos < len(digit_weights):
                                weights[i, k] = digit_weights[pos]
                                pos += 1
    
                    except:
                        # fallback to uniform weight
                        for k in range(start, end):
                            weights[i, k] = 1.0
    
                    j = end
                    continue
    
                j += 1
    
        return weights

    def evaluate(self, eval_dataset=None, **kwargs):
        """
        Run evaluation and compute geolocation-specific metrics.
        
        Metrics:
        - Average distance error (km)
        - Median distance error (km)
        - Percentage of predictions within [1, 25, 200, 750, 2500] km thresholds
        """
        results = super().evaluate(eval_dataset=eval_dataset, **kwargs)
        logger.info("Evaluating Haversine distance and thresholds...")
        
        model = self.model
        model.eval()
        device = next(model.parameters()).device
        loader = torch.utils.data.DataLoader(
            eval_dataset or self.eval_dataset, 
            batch_size=8, 
            collate_fn=self.data_collator
        )

        coords_pred, coords_gt = [], []
        for batch in tqdm(loader, desc="Eval Haversine"):
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.no_grad():
                eos_id = self.processing_class.tokenizer.convert_tokens_to_ids(")")
                base_model = model.module if hasattr(model, "module") else model
                gen = base_model.generate(**inputs, max_new_tokens=32, eos_token_id=eos_id)
                outputs = self.processing_class.batch_decode(gen, skip_special_tokens=True)

            # Parse predictions and ground truth
            for i, text in enumerate(outputs):
                match = re.search(r"\(([-\d\.]+),\s*([-\d\.]+)\)", text)
                if match:
                    lat, lon = float(match.group(1)), float(match.group(2))
                    coords_pred.append((lat, lon))
                    
                    # Extract ground truth from labels
                    label_ids = batch["labels"][i]
                    label_ids = [token_id for token_id in label_ids if token_id != -100 and token_id is not None]
                    tgt_text = self.processing_class.decode(label_ids, skip_special_tokens=True)
                    m2 = re.search(r"\(([-\d\.]+),\s*([-\d\.]+)\)", tgt_text)
                    if m2:
                        coords_gt.append((float(m2.group(1)), float(m2.group(2))))

        # Calculate distance metrics
        dists = [haversine(p, t) for p, t in zip(coords_pred, coords_gt)]
        metrics = {
            "eval_avg_dist_km": sum(dists)/len(dists),
            "eval_median_dist_km": sorted(dists)[len(dists)//2],
        }
        
        # Calculate threshold accuracies
        for k in [1, 25, 200, 750, 2500]:
            metrics[f"pct_within_{k}km"] = sum(d <= k for d in dists) / len(dists)
            
        logger.info(f"Evaluation metrics: {metrics}")
        results.update(metrics)
        return results
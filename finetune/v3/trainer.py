import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Trainer
import re
from tqdm import tqdm
import logging
from typing import Dict, Any, Tuple

from utils import haversine

logger = logging.getLogger(__name__)

_COORD_RE = re.compile(r"\(?\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)?")

def _parse_coords_from_text(text):
    m = _COORD_RE.search(text)
    if not m:
        return None
    try:
        return float(m.group(1)), float(m.group(2))
    except Exception:
        return None

def _build_allowed_vocab_mask(tokenizer):
    """
    Returns a 1D bool tensor [vocab] where True means the token decodes to only allowed characters.
    """
    allowed = set("+-0123456789.,() ")
    
    if hasattr(tokenizer, 'tokenizer'):
        tokenizer = tokenizer.tokenizer
    
    vocab_size = len(tokenizer)
    mask = []
    
    # decode per-id; skip special tokens
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    for tid in range(vocab_size):
        if tid in special_ids:
            mask.append(False)
            continue
        try:
            s = tokenizer.decode([tid], skip_special_tokens=True)
        except Exception:
            s = ""
        ok = len(s) > 0 and all(ch in allowed for ch in s)
        mask.append(ok)
    return torch.tensor(mask, dtype=torch.bool)

# ============================================================================
# Weighted CE Loss on CoordSpan
# ============================================================================

class GeoTrainer(Trainer):
    """
    Trainer with:
    - single CE loss
    - weights=1.0 on coord span; base elsewhere (w_base)
    - constrained logits inside coord span
    """
    def __init__(self, *args, tokenizer=None, processing_class=None,
                 w_base: float = 0.4, constrain_logits: bool = True, **kwargs):
        super().__init__(*args, **kwargs)

        if tokenizer is None:
            if processing_class is not None and hasattr(processing_class, "tokenizer"):
                tokenizer = processing_class.tokenizer
            else:
                raise ValueError("GeoTrainer requires `tokenizer` or `processing_class.tokenizer`.")
        self.tokenizer = tokenizer
        self.processing_class = processing_class

        self.w_base = float(w_base)
        self.constrain_logits = bool(constrain_logits)
        self._allowed_vocab_mask = _build_allowed_vocab_mask(self.tokenizer).unsqueeze(0)  # (1, V)

    @torch.no_grad()
    def _in_span_mask(self, spans, T):
        """Build boolean mask (B,T) where True iff position j is in [start,end)."""
        B = spans.size(0)
        ar = torch.arange(T, device=spans.device).unsqueeze(0).expand(B, T)
        start = spans[:, 0].unsqueeze(1)
        end = spans[:, 1].unsqueeze(1)
        return (ar >= start) & (ar < end)
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        spans  = inputs.pop("coord_spans")

        # The print statements are kept for debugging consistency
        # print(f"input_ids shape: {inputs['input_ids'].shape}")
        # print(f"labels shape: {labels.shape}")

        outputs = model(**inputs)
        logits = outputs.logits                       # (B, T, V)

        # print(f"logits shape: {logits.shape}")
        # print(f"Are they equal? {logits.shape[1] == labels.shape[1]}")

        shift_logits = logits[:, :-1, :]              # (B, T-1, V)
        shift_labels = labels[:, 1:]                  # (B, t-1)

        # --- Align lengths: keep the last t-1 steps from logits ---
        B, TL, V = shift_logits.shape                 # TL = T-1
        _, tL    = shift_labels.shape                 # tL = t-1
        if TL < tL:
            raise RuntimeError(f"logits shorter than labels: {TL} < {tL}")
        if TL != tL:
            shift_logits = shift_logits[:, TL - tL:, :]   # (B, t-1, V)

        # Build in-span mask over LABEL timeline (t tokens), then shift
        in_span_full = self._in_span_mask(spans, labels.size(1))  # (B, t)
        in_span = in_span_full[:, 1:]                              # (B, t-1)
        valid   = (shift_labels != -100)

        # Weights
        weights = torch.full_like(shift_labels, fill_value=self.w_base, dtype=shift_logits.dtype)
        weights = weights.masked_fill(~valid, 0.0)
        weights = torch.where(in_span & valid, torch.ones_like(weights), weights)

        # Constrain logits only on coord span positions
        if self.constrain_logits:
            allowed_mask = self._allowed_vocab_mask.to(shift_logits.device)  # (1, V)
            neg_inf = torch.finfo(shift_logits.dtype).min
            pos_mask = (in_span & valid).unsqueeze(-1)                       # (B, t-1, 1)
            
            # --- CORRECTED LOGIC ---
            # Create a combined mask: True iff position is in span AND token is forbidden (~allowed_mask)
            forbidden_mask_at_pos = pos_mask & (~allowed_mask)
            # Apply the combined mask using masked_fill to set forbidden tokens to neg_inf
            shift_logits = shift_logits.masked_fill(forbidden_mask_at_pos, neg_inf)
            # --- END CORRECTED LOGIC ---


        # CE and weighted average
        loss_flat = F.cross_entropy(
            shift_logits.reshape(-1, V),
            shift_labels.reshape(-1),
            reduction="none",
            ignore_index=-100,
        ).view(B, tL)

        loss = (loss_flat * weights).sum() / weights.sum().clamp(min=1.0)
        return (loss, outputs) if return_outputs else loss


    def evaluate(self, eval_dataset=None, **kwargs):
        """Generate, parse coords, compute distance metrics."""
        results = super().evaluate(eval_dataset=eval_dataset, **kwargs)

        self.model.eval()
        preds, gts = [], []
        gen_kwargs = dict(max_new_tokens=32, do_sample=False)
        dataloader = self.get_eval_dataloader(eval_dataset)
        tokenizer = self.tokenizer

        for batch in dataloader:
            batch = {k: v.to(self.model.device) for k, v in batch.items() if k not in ("labels", "coord_spans")}
            with torch.no_grad():
                gen_ids = self.model.generate(**batch, **gen_kwargs)
            input_len = batch["input_ids"].shape[1]
            gen_only = gen_ids[:, input_len:]
            txts = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
            preds.extend(txts)

        if eval_dataset is not None:
            for i in range(len(eval_dataset)):
                y_ids = eval_dataset[i]["labels"]
                y_text = self.tokenizer.decode(y_ids[y_ids != -100], skip_special_tokens=True)
                gts.append(y_text)

        coords_pred, coords_gt = [], []
        for pt, gt in zip(preds, gts):
            pc = _parse_coords_from_text(pt)
            gc = _parse_coords_from_text(gt)
            if pc and gc:
                coords_pred.append(pc)
                coords_gt.append(gc)

        if coords_pred:
            dists = [haversine(p, t) for p, t in zip(coords_pred, coords_gt)]
            dists_sorted = sorted(dists)
            mid = dists_sorted[len(dists_sorted)//2]
            results.update({
                "eval_avg_dist_km": sum(dists)/len(dists),
                "eval_median_dist_km": mid,
                "pct_within_1km": sum(d <= 1 for d in dists)/len(dists),
                "pct_within_25km": sum(d <= 25 for d in dists)/len(dists),
                "pct_within_200km": sum(d <= 200 for d in dists)/len(dists),
                "pct_within_750km": sum(d <= 750 for d in dists)/len(dists),
                "pct_within_2500km": sum(d <= 2500 for d in dists)/len(dists),
            })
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
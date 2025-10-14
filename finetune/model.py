import torch
import torch.nn as nn
import lightning as pl
import logging
import json
import re
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    get_linear_schedule_with_warmup
)
from peft import LoraConfig, get_peft_model, TaskType
from torch.optim import AdamW
from utils import calculate_haversine_distance

# Get logger for this module
logger = logging.getLogger(__name__)

class QwenGeolocationModel(pl.LightningModule):
    """
    Lightning module for fine-tuning Qwen2.5-VL on geolocation task.
    Supports LoRA for parameter-efficient fine-tuning and curriculum learning.
    """
    
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)
        
        # Initialize processor (using AutoProcessor as per official docs)
        logger.info(f"Loading AutoProcessor from {hparams.model_name}")
        self.processor = AutoProcessor.from_pretrained(
            hparams.model_name,
            trust_remote_code=True
        )
        
        # Initialize model
        logger.info(f"Loading Qwen2.5-VL model from {hparams.model_name}")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            hparams.model_name,
            dtype=torch.float16 if hparams.fp16 else torch.float32,
            trust_remote_code=True
            # device_map='auto'
        )

        # In model.py, in __init__ after self.model is loaded:
        self.model.gradient_checkpointing_enable()
        self.model.enable_input_require_grads()
        logger.info("Gradient checkpointing enabled (trades compute for memory)")
        
        # Apply LoRA if enabled
        if hparams.use_lora:
            self._setup_lora()
        
        # Tracking for logging
        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.training_losses = []
        self.validation_losses = []
        self.validation_metrics = {
            'continent_acc': [],
            'country_acc': [],
            'state_acc': [],
            'town_acc': [],
            'coord_error_km': []
        }
        
        # Data loaders (set externally by finetune.py for curriculum learning)
        self.current_train_loader = None  # Changes per curriculum stage
        self.fixed_val_loader = None      # Fixed across all stages
    
    def _setup_lora(self):
        """Configure and apply LoRA to the model"""
        logger.info(f"Applying LoRA with r={self.hparams.lora_r}, alpha={self.hparams.lora_alpha}")
        
        # LoRA configuration for Qwen2.5-VL
        lora_config = LoraConfig(
            r=self.hparams.lora_r,
            lora_alpha=self.hparams.lora_alpha,
            target_modules=[
                "q_proj",
                "k_proj", 
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj"
            ],
            lora_dropout=self.hparams.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
    
    def train_dataloader(self):
        """Return current training dataloader (changes per curriculum stage)"""
        if self.current_train_loader is None:
            raise ValueError("Training dataloader not set. Call model.current_train_loader = ... first")
        return self.current_train_loader
    
    def val_dataloader(self):
        """Return fixed validation dataloader (same across all curriculum stages)"""
        if self.fixed_val_loader is None:
            raise ValueError("Validation dataloader not set. Call model.fixed_val_loader = ... first")
        return self.fixed_val_loader
    
    def forward(self, input_ids, attention_mask, pixel_values=None, 
                image_grid_thw=None, labels=None):
        """
        Forward pass through Qwen2.5-VL model.
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            labels=labels,
            return_dict=True
        )
        return outputs
    
    def training_step(self, batch, batch_idx):
        """Training step"""
        outputs = self(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            pixel_values=batch.get('pixel_values'),
            image_grid_thw=batch.get('image_grid_thw'),
            labels=batch['labels']
        )
        
        loss = outputs.loss
        
        self.log('train_loss', loss, on_step=True, on_epoch=True, 
                 prog_bar=True, logger=True, sync_dist=True)
        
        self.training_step_outputs.append({'loss': loss.detach()})
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step with metric calculation"""
        outputs = self(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            pixel_values=batch.get('pixel_values'),
            image_grid_thw=batch.get('image_grid_thw'),
            labels=batch['labels']
        )
        
        loss = outputs.loss
        
        # Generate predictions for evaluation
        generated_ids = self.model.generate(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            pixel_values=batch.get('pixel_values'),
            image_grid_thw=batch.get('image_grid_thw'),
            max_new_tokens=128,
            do_sample=False
        )

        # Trimmed generated ids:
        trimmed_generated_ids = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(batch['input_ids'], generated_ids)
        ]

        # Decode predictions
        predictions = self.processor.batch_decode(
            trimmed_generated_ids, 
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )
        
        # Calculate metrics
        batch_metrics = self._calculate_batch_metrics(
            predictions, 
            batch['target_dicts'],
            batch['metadata']
        )
        
        self.log('val_loss', loss, on_step=False, on_epoch=True,
                 prog_bar=True, logger=True, sync_dist=True)
        
        self.validation_step_outputs.append({
            'val_loss': loss.detach(),
            'metrics': batch_metrics
        })
        
        return {'val_loss': loss, 'metrics': batch_metrics}
    
    def _calculate_batch_metrics(self, predictions, target_dicts, metadata):
        """
        Calculate geolocation metrics for a batch.
        Returns aggregated metrics.
        """
        continent_correct = 0
        country_correct = 0
        state_correct = 0
        town_correct = 0
        coord_errors = []
        
        for pred_text, gt_dict, meta in zip(predictions, target_dicts, metadata):
            # Parse predicted JSON output
            pred_dict = self._parse_json_output(pred_text)
            
            if pred_dict is None:
                logger.warning(f"Failed to parse prediction for img_idx {meta['img_idx']}: {pred_text[:100]}")
                continue
            
            # Continent accuracy
            if pred_dict.get('continent', '').lower() == gt_dict['continent'].lower():
                continent_correct += 1
            
            # Country accuracy
            if pred_dict.get('country', '').lower() == gt_dict['country'].lower():
                country_correct += 1
            
            # State accuracy
            if pred_dict.get('state', '').lower() == gt_dict['state'].lower():
                state_correct += 1
            
            # Town accuracy (handle None values)
            pred_town = pred_dict.get('town')
            gt_town = gt_dict.get('town')
            if pred_town is not None and gt_town is not None:
                if pred_town.lower() == gt_town.lower():
                    town_correct += 1
            elif pred_town is None and gt_town is None:
                town_correct += 1  # Both null counts as correct
            
            # Coordinate error (Haversine distance)
            pred_coords = pred_dict.get('coordinates', {})
            if pred_coords.get('lat') is not None and pred_coords.get('lon') is not None:
                try:
                    error_km = calculate_haversine_distance(
                        gt_dict['coordinates']['lat'], 
                        gt_dict['coordinates']['lon'],
                        pred_coords['lat'], 
                        pred_coords['lon']
                    )
                    coord_errors.append(error_km)
                except Exception as e:
                    logger.warning(f"Error calculating distance: {e}")
        
        batch_size = len(predictions)
        return {
            'continent_acc': continent_correct / batch_size if batch_size > 0 else 0.0,
            'country_acc': country_correct / batch_size if batch_size > 0 else 0.0,
            'state_acc': state_correct / batch_size if batch_size > 0 else 0.0,
            'town_acc': town_correct / batch_size if batch_size > 0 else 0.0,
            'coord_error_km': sum(coord_errors) / len(coord_errors) if coord_errors else 0.0,
            'batch_size': batch_size
        }
    
    def _parse_json_output(self, text):
        """
        Parse JSON output from model prediction.
        Handles various edge cases and malformed JSON.
        """
        try:
            # Try to find JSON object in the text
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                parsed = json.loads(json_str)
                return parsed
            else:
                return None
        except json.JSONDecodeError:
            return None
    
    def on_train_epoch_end(self):
        """Aggregate and log training metrics"""
        if not self.training_step_outputs:
            return
        
        avg_loss = torch.stack([x['loss'] for x in self.training_step_outputs]).mean()
        self.training_losses.append(avg_loss.item())
        
        self.log('train_loss_epoch', avg_loss, prog_bar=True, logger=True)
        logger.info(f"Training epoch ended - Average loss: {avg_loss.item():.4f}")
        
        self.training_step_outputs.clear()
    
    def on_validation_epoch_end(self):
        """Aggregate and log validation metrics"""
        if not self.validation_step_outputs:
            return
        
        # Average loss
        avg_loss = torch.stack([x['val_loss'] for x in self.validation_step_outputs]).mean()
        self.validation_losses.append(avg_loss.item())
        
        # Aggregate metrics across batches
        total_samples = sum(x['metrics']['batch_size'] for x in self.validation_step_outputs)
        
        if total_samples == 0:
            logger.warning("No samples in validation epoch")
            self.validation_step_outputs.clear()
            return
        
        continent_acc = sum(
            x['metrics']['continent_acc'] * x['metrics']['batch_size'] 
            for x in self.validation_step_outputs
        ) / total_samples
        
        country_acc = sum(
            x['metrics']['country_acc'] * x['metrics']['batch_size'] 
            for x in self.validation_step_outputs
        ) / total_samples
        
        state_acc = sum(
            x['metrics']['state_acc'] * x['metrics']['batch_size'] 
            for x in self.validation_step_outputs
        ) / total_samples
        
        town_acc = sum(
            x['metrics']['town_acc'] * x['metrics']['batch_size'] 
            for x in self.validation_step_outputs
        ) / total_samples
        
        coord_error = sum(
            x['metrics']['coord_error_km'] * x['metrics']['batch_size'] 
            for x in self.validation_step_outputs
        ) / total_samples
        
        # Log metrics
        self.log('val_loss_epoch', avg_loss, prog_bar=True, logger=True)
        self.log('val_continent_acc', continent_acc, prog_bar=True, logger=True)
        self.log('val_country_acc', country_acc, prog_bar=True, logger=True)
        self.log('val_state_acc', state_acc, prog_bar=True, logger=True)
        self.log('val_town_acc', town_acc, prog_bar=True, logger=True)
        self.log('val_coord_error_km', coord_error, prog_bar=True, logger=True)
        
        # Store for tracking
        self.validation_metrics['continent_acc'].append(continent_acc)
        self.validation_metrics['country_acc'].append(country_acc)
        self.validation_metrics['state_acc'].append(state_acc)
        self.validation_metrics['town_acc'].append(town_acc)
        self.validation_metrics['coord_error_km'].append(coord_error)
        
        # Log to logger as well
        logger.info(f"\nValidation Epoch Metrics:")
        logger.info(f"  Loss: {avg_loss.item():.4f}")
        logger.info(f"  Continent Acc: {continent_acc:.4f}")
        logger.info(f"  Country Acc: {country_acc:.4f}")
        logger.info(f"  State Acc: {state_acc:.4f}")
        logger.info(f"  Town Acc: {town_acc:.4f}")
        logger.info(f"  Coord Error: {coord_error:.2f} km\n")
        
        self.validation_step_outputs.clear()
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler"""
        model = self.model
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": self.hparams.weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]

        optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=self.hparams.learning_rate,  
            eps=1e-8
        )

        # Calculate training steps
        num_training_steps = len(self.train_dataloader()) * self.trainer.max_epochs
        num_warmup_steps = int(num_training_steps * self.hparams.warmup_ratio)

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
        
        logger.info(f"Optimizer configured: LR={self.hparams.learning_rate}, "
                   f"Steps={num_training_steps}, Warmup={num_warmup_steps}")

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
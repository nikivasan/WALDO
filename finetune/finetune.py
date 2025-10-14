import os
os.environ['HF_HOME'] = '/storage/ice1/5/7/nvasan7/huggingface_cache'
os.environ['HF_HUB_CACHE'] = '/storage/ice1/5/7/nvasan7/huggingface_cache/hub'
os.environ['HF_DATASETS_CACHE'] = '/storage/ice1/5/7/nvasan7/huggingface_cache/datasets'

import argparse
import logging
import json
from pathlib import Path
import pandas as pd
import torch
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from torch.utils.data import DataLoader

from dataset import GeolocationDataset, collate_fn
from model import QwenGeolocationModel
from utils import setup_logging, save_config, calculate_haversine_distance, plot_training_metrics


torch.set_float32_matmul_precision('medium')
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

################################### CONFIGURATION ########################################################

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-VL for geolocation")
    
    # Paths
    parser.add_argument("--data_dir", type=str, 
                        default="/home/hice1/nvasan7/.cache/kagglehub/datasets/paulchambaz/google-street-view/versions/1/dataset",
                        help="Path to image directory")
    parser.add_argument("--csv_path", type=str, 
                        default="/home/hice1/nvasan7/scratch/WALDO/finetune/gsv_10k_cleaned.csv",
                        help="Path to preprocessed CSV file")
    parser.add_argument("--output_dir", type=str, default="./run",
                        help="Base output directory (will create run-1, run-2, etc.)")
    
    # Model
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct",
                        help="Pretrained model name")
    parser.add_argument("--use_lora", action="store_true", default=True,
                        help="Use LoRA for parameter-efficient fine-tuning")
    parser.add_argument("--lora_r", type=int, default=32,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=64,
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05,
                        help="LoRA dropout")
    
    # Training
    parser.add_argument("--curriculum", action="store_true", default=True,
                        help="Use curriculum learning based on locatability")
    parser.add_argument("--train_batch_size", type=int, default=2,
                        help="Training batch size per device")
    parser.add_argument("--eval_batch_size", type=int, default=4,
                        help="Evaluation batch size per device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=32,
                        help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                        help="Max gradient norm for clipping")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Warmup ratio")
    
    # Curriculum stages
    parser.add_argument("--stage1_epochs", type=int, default=2,
                        help="Epochs for Stage 1 (Easy images)")
    parser.add_argument("--stage2_epochs", type=int, default=2,
                        help="Epochs for Stage 2 (Medium images)")
    parser.add_argument("--stage3_epochs", type=int, default=2,
                        help="Epochs for Stage 3 (Hard images)")
    parser.add_argument("--stage4_epochs", type=int, default=0,
                        help="Optional Stage 4 (All mixed). Set to 0 to skip")
    
    # Data
    parser.add_argument("--val_split", type=float, default=0.1,
                        help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="DataLoader num workers")
    
    # Hardware
    parser.add_argument("--n_gpu", type=int, default=1,
                        help="Number of GPUs")
    parser.add_argument("--fp16", action="store_true", default=False,
                        help="Use mixed precision training")
    
    return parser.parse_args()


def get_next_run_dir(base_dir):
    """
    Find the next available run directory (run-1, run-2, etc.)
    
    Args:
        base_dir: Base directory path (e.g., "./run")
    
    Returns:
        Path to next run directory (e.g., "./run/run-3")
    """
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    
    # Find existing run directories
    existing_runs = []
    for item in base_dir.iterdir():
        if item.is_dir() and item.name.startswith("run-"):
            try:
                run_num = int(item.name.split("-")[1])
                existing_runs.append(run_num)
            except (IndexError, ValueError):
                continue
    
    # Get next run number
    next_run_num = max(existing_runs, default=0) + 1
    next_run_dir = base_dir / f"run-{next_run_num}"
    
    return next_run_dir

################################### MAIN TRAINING ########################################################

def main():
    args = parse_args()
    
    # Setup - create next run directory
    output_dir = get_next_run_dir(args.output_dir)
    
    logger = setup_logging(output_dir)
    logger.info(f"="*80)
    logger.info(f"Starting new training run: {output_dir.name}")
    logger.info(f"Full path: {output_dir.absolute()}")
    logger.info(f"="*80)
    logger.info(f"Arguments: {args}")
    
    save_config(args, output_dir / "config.json")
    pl.seed_everything(args.seed)
    
    # Load data
    logger.info(f"Loading data from {args.csv_path}")
    df = pd.read_csv(args.csv_path)
    logger.info(f"Total samples: {len(df)}")
    
    # Log locatability distribution
    logger.info("\nLocatability distribution:")
    if 'locatability_value' in df.columns:
        logger.info(df['locatability_value'].value_counts())
        logger.info(f"Easy: {len(df[df['locatability_value'] == 'easy'])}")
        logger.info(f"Medium: {len(df[df['locatability_value'] == 'medium'])}")
        logger.info(f"Hard: {len(df[df['locatability_value'] == 'hard'])}")
    else:
        logger.info(f"Easy (≥0.4): {len(df[df['locatability_score'] >= 0.4])}")
        logger.info(f"Medium (0.2-0.4): {len(df[(df['locatability_score'] >= 0.2) & (df['locatability_score'] < 0.4)])}")
        logger.info(f"Hard (<0.2): {len(df[df['locatability_score'] < 0.2])}")
    
    # Initialize model
    logger.info(f"Initializing model: {args.model_name}")
    model = QwenGeolocationModel(args)
    
    # CREATE FIXED VALIDATION SPLIT (stays consistent across all stages)
    from dataset import create_val_split, create_train_loader, create_val_loader
    
    full_train_df, val_df = create_val_split(df, args)
    
    # Create validation loader ONCE (will be reused for all curriculum stages)
    val_loader = create_val_loader(val_df, model.processor, args)
    model.fixed_val_loader = val_loader  # Store in model for reuse
    
    logger.info(f"\nFixed validation set: {len(val_df)} samples")
    logger.info(f"Available training samples: {len(full_train_df)} samples")
    logger.info("Validation set will remain CONSTANT across all curriculum stages\n")
    
    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        filename="checkpoint-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
        save_last=True,
        verbose=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=3,
        mode="min",
        verbose=True
    )
    
    # Trainer configuration
    trainer_params = dict(
        accelerator="gpu" if args.n_gpu > 0 else "cpu",
        devices=args.n_gpu if args.n_gpu > 0 else 1,
        precision=16 if args.fp16 else 32,
        gradient_clip_val=args.max_grad_norm,
        accumulate_grad_batches=args.gradient_accumulation_steps,
        callbacks=[checkpoint_callback, early_stop_callback],
        log_every_n_steps=10,
        default_root_dir=str(output_dir),
    )
    
    if args.curriculum:
        logger.info("\n" + "="*80)
        logger.info("CURRICULUM LEARNING ENABLED")
        logger.info("="*80)
        
        # Stage 1: Easy images
        if args.stage1_epochs > 0:
            logger.info("\n" + "-"*80)
            logger.info("STAGE 1: Training on EASY images (locatability_value == 'easy')")
            logger.info("-"*80)
            
            stage1_train_df = full_train_df[full_train_df['locatability_value'] == 'easy']
            logger.info(f"Stage 1 training samples: {len(stage1_train_df)}")
            
            # Create NEW train loader for this stage, but keep SAME val loader
            train_loader = create_train_loader(stage1_train_df, model.processor, args)
            model.current_train_loader = train_loader
    
            trainer = pl.Trainer(**trainer_params, max_epochs=args.stage1_epochs)
            trainer.fit(model)
            
            # Save stage checkpoint
            trainer.save_checkpoint(output_dir / "checkpoints" / "stage1_final.ckpt")
            logger.info("Stage 1 completed. Checkpoint saved.")
        
        # Stage 2: Medium images
        if args.stage2_epochs > 0:
            logger.info("\n" + "-"*80)
            logger.info("STAGE 2: Training on MEDIUM images (locatability_value == 'medium')")
            logger.info("-"*80)
            
            stage2_train_df = full_train_df[full_train_df['locatability_value'] == 'medium']
            logger.info(f"Stage 2 training samples: {len(stage2_train_df)}")
            
            # Create NEW train loader, SAME val loader
            train_loader = create_train_loader(stage2_train_df, model.processor, args)
            model.current_train_loader = train_loader
            
            trainer = pl.Trainer(**trainer_params, max_epochs=args.stage2_epochs)
            trainer.fit(model)
            
            trainer.save_checkpoint(output_dir / "checkpoints" / "stage2_final.ckpt")
            logger.info("Stage 2 completed. Checkpoint saved.")
        
        # Stage 3: Hard images
        if args.stage3_epochs > 0:
            logger.info("\n" + "-"*80)
            logger.info("STAGE 3: Training on HARD images (locatability_value == 'hard')")
            logger.info("-"*80)
            
            # Reduce learning rate for hard images
            model.hparams.learning_rate = args.learning_rate * 0.5
            logger.info(f"Reduced learning rate to {model.hparams.learning_rate}")
            
            stage3_train_df = full_train_df[full_train_df['locatability_value'] == 'hard']
            logger.info(f"Stage 3 training samples: {len(stage3_train_df)}")
            
            # Create NEW train loader, SAME val loader
            train_loader = create_train_loader(stage3_train_df, model.processor, args)
            model.current_train_loader = train_loader
            
            trainer = pl.Trainer(**trainer_params, max_epochs=args.stage3_epochs)
            trainer.fit(model)
            
            trainer.save_checkpoint(output_dir / "checkpoints" / "stage3_final.ckpt")
            logger.info("Stage 3 completed. Checkpoint saved.")
        
        # Stage 4 (Optional): All mixed
        if args.stage4_epochs > 0:
            logger.info("\n" + "-"*80)
            logger.info("STAGE 4 (OPTIONAL): Training on ALL images mixed")
            logger.info("-"*80)
            
            logger.info(f"Stage 4 training samples: {len(full_train_df)}")
            
            # Use full training set, SAME val loader
            train_loader = create_train_loader(full_train_df, model.processor, args)
            model.current_train_loader = train_loader
            
            trainer = pl.Trainer(**trainer_params, max_epochs=args.stage4_epochs)
            trainer.fit(model)
            
            trainer.save_checkpoint(output_dir / "checkpoints" / "stage4_final.ckpt")
            logger.info("Stage 4 completed. Checkpoint saved.")
    
    else:
        # Standard training (no curriculum)
        logger.info("\n" + "="*80)
        logger.info("STANDARD TRAINING (No curriculum)")
        logger.info("="*80)
        
        total_epochs = args.stage1_epochs + args.stage2_epochs + args.stage3_epochs
        
        train_loader = create_train_loader(full_train_df, model.processor, args)
        model.current_train_loader = train_loader
        
        trainer = pl.Trainer(**trainer_params, max_epochs=total_epochs)
        trainer.fit(model)
    
    logger.info("\n" + "="*80)
    logger.info("TRAINING COMPLETED")
    logger.info("="*80)
    logger.info(f"Final model saved to: {output_dir / 'checkpoints'}")
    
    # Generate and save plots
    plot_training_metrics(model, output_dir)

    # Save model for inference
    logger.info("\n" + "="*80)
    logger.info("SAVING MODEL FOR INFERENCE")
    logger.info("="*80)

    final_model_dir = output_dir / "final_model"
    final_model_dir.mkdir(exist_ok=True)
    model.model = model.model.merge_and_unload() # Merge LoRA weights into base model for faster inference
    model.model.save_pretrained(final_model_dir)
    model.processor.save_pretrained(final_model_dir)

    logger.info(f"Final model saved to: {final_model_dir}")
    logger.info("This model is ready for inference and RAG integration!")
    logger.info("="*80)

    # final log
    logger.info(f"\nAll outputs saved to: {output_dir.absolute()}")
    logger.info("="*80)

if __name__ == "__main__":
    main()
import os
os.environ['HF_HOME'] = '/storage/ice1/5/7/nvasan7/huggingface_cache'
os.environ['HF_DATASETS_CACHE'] = '/storage/ice1/5/7/nvasan7/huggingface_cache'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['WANDB_DISABLED'] = 'true' 

import sys
import gc
import logging
from datetime import datetime, timedelta
import torch
import torch.distributed as dist
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
    AutoTokenizer,
    Trainer
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel


from config import *
from dataset import GeoCoordTextDataset
from collate import GeoTextCollator
from trainer import WeightedTokenLossTrainer, GeoTrainer
from callbacks import DebugCallback, TrainingLossPrinterCallback, MemoryClearCallback


# ============================================================================
# Setup HuggingFace Login
# ============================================================================

from huggingface_hub import login
login(
    token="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"
)

# ============================================================================
# Setup Logging
# ============================================================================
sys.stdout = open(LOG_PATH, "w")
sys.stderr = sys.stdout
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# Data Loading and Splitting
# ============================================================================
def split_curriculum(df):
    """
    Split dataset by difficulty level (easy, medium, hard) for curriculum learning.
    Each difficulty level is split into train/eval/test with 80/10/10 ratio.
    """
    def split_sub(sub):
        train, temp = train_test_split(sub, test_size=0.2, random_state=42)
        eval, test = train_test_split(temp, test_size=0.5, random_state=42)
        return train, eval, test

    dfs = [split_sub(df[df["locatability_value"] == level]) for level in ["easy", "medium", "hard"]]
    train = pd.concat([x[0] for x in dfs])
    eval = pd.concat([x[1] for x in dfs])
    test = pd.concat([x[2] for x in dfs])
    return train.reset_index(drop=True), eval.reset_index(drop=True), test.reset_index(drop=True)


# logger.info("Loading tokenizer...")
# tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

logger.info("Loading processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID, use_fast=False)

logger.info(f"Original tokenizer size: {len(processor.tokenizer)}")
num_added = processor.tokenizer.add_special_tokens({
    "additional_special_tokens": ["<coord>", "</coord>"]
})
logger.info(f"Added {num_added} special tokens to tokenizer")
logger.info(f"New tokenizer size: {len(processor.tokenizer)}")


logger.info("Reading CSV...")
df = pd.read_csv(CSV_PATH)
df["image_path"] = df["image_path"].apply(lambda x: os.path.join(IMAGE_DIR, x))
logger.info(f"Loaded {len(df)} samples.")

train_df, eval_df, test_df = split_curriculum(df)


# ============================================================================
# Model Loading
# ============================================================================
# Quantization config
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=USE_4BIT_QUANTIZATION,
    bnb_4bit_compute_dtype=torch.bfloat16
) if USE_4BIT_QUANTIZATION else None

# DDP setup
local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(local_rank)

if torch.cuda.device_count() > 1 and dist.is_available():
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(seconds=180)
    )

device_map = {"": f"cuda:{local_rank}"} if torch.cuda.is_available() else "auto"

logger.info("Loading model...")
base_model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_cfg,
    device_map=device_map,
    dtype=torch.bfloat16 if USE_BF16 else torch.float32,
)

# tokenizer size 
# logger.info(f"Model embedding size BEFORE resize: {base_model.get_input_embeddings().weight.shape[0]}")
# logger.info(f"Resizing model embeddings to {len(processor.tokenizer)}...")
base_model.resize_token_embeddings(len(processor.tokenizer))
embedding_size = base_model.get_input_embeddings().weight.shape[0]
# logger.info(f"Model embedding size AFTER resize: {embedding_size}")
# assert len(processor.tokenizer) == embedding_size, \
#     f"Size mismatch! Tokenizer: {len(processor.tokenizer)}, Model: {embedding_size}"
# logger.info("✓ Sizes match!")

# Apply LoRA
peft_cfg = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=LORA_TARGET_MODULES,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(base_model, peft_cfg)

if GRADIENT_CHECKPOINTING:
    model.gradient_checkpointing_enable()
    logger.info("Gradient checkpointing enabled")


# ============================================================================
# Dataset and Collator Setup
# ============================================================================
train_dataset = GeoCoordTextDataset(train_df, processor)
eval_dataset = GeoCoordTextDataset(eval_df, processor)
collator = GeoTextCollator(processor)

# Log test mode status
if TEST_MODE:
    logger.info("=" * 70)
    logger.info("⚠️  TEST MODE ENABLED")
    logger.info(f"   Training: {TRAIN_SAMPLES} samples per stage")
    logger.info(f"   Evaluation: {EVAL_SAMPLES} samples")
    logger.info(f"   Epochs: {NUM_EPOCHS}")
    logger.info(f"   Stages: {DIFFICULTY_LEVELS}")
    logger.info("=" * 70)


# ============================================================================
# Training Arguments
# ============================================================================
args = TrainingArguments(
    output_dir=SAVE_DIR,
    num_train_epochs=NUM_EPOCHS,
    warmup_steps=WARMUP_STEPS,
    per_device_train_batch_size=BATCH_SIZE_TRAIN,
    per_device_eval_batch_size=BATCH_SIZE_EVAL,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    learning_rate=LEARNING_RATE,
    bf16=USE_BF16,
    logging_steps=LOGGING_STEPS,
    ddp_find_unused_parameters=False,
    remove_unused_columns=False,
    report_to=REPORT_TO,
    gradient_checkpointing=GRADIENT_CHECKPOINTING,
    # push_to_hub=PUSH_TO_HUB,
    # hub_model_id=HF_HUB_MODEL_ID if PUSH_TO_HUB else None,
    # hub_strategy=HUB_STRATEGY,
    save_strategy=SAVE_STRATEGY,
    save_total_limit=SAVE_TOTAL_LIMIT
)


# ============================================================================
# Trainer Setup
# ============================================================================
if CE_ONLY:
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=processor,
        callbacks=[
            TrainingLossPrinterCallback(),
            DebugCallback(eval_df, processor, freq=DEBUG_CALLBACK_FREQ),
            MemoryClearCallback()
        ]
    )
elif COORD_SPAN_CE:
        trainer = GeoTrainer(
        model=model,
        args=args,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor,
        # tokenizer=processor.tokenizer,
        w_base=W_BASE,
        callbacks=[
            TrainingLossPrinterCallback(),
            DebugCallback(eval_df, processor, freq=DEBUG_CALLBACK_FREQ),
            MemoryClearCallback()
        ]
    )


# ============================================================================
# Print Sample Training Targets (Debugging)
# ============================================================================
logger.info("Sample training targets:")
for i in range(min(5, len(train_dataset))):
    sample = train_dataset[i]
    tokens = sample['labels']
    target_text = processor.tokenizer.decode(tokens[tokens != -100])
    logger.info(f"Sample {i}: {target_text}")


# ============================================================================
# Curriculum Training Loop
# ============================================================================
logger.info(f"Starting fine-tuning at {datetime.now()}")

difficulty_levels = DIFFICULTY_LEVELS
train_dfs = {l: train_df[train_df["locatability_value"] == l] for l in difficulty_levels}
eval_dfs = {l: eval_df[eval_df["locatability_value"] == l] for l in difficulty_levels}

checkpoint_path = None

for i, level in enumerate(difficulty_levels):
    logger.info(f"Starting stage {i+1}/{len(difficulty_levels)}: {level}")

    # Get current train and cumulative eval
    curr_train_df = train_dfs[level].reset_index(drop=True)
    cumulative_eval_df = pd.concat([eval_dfs[l] for l in difficulty_levels[:i+1]]).reset_index(drop=True)  

    # Apply test mode limits if enabled
    if TEST_MODE:
        curr_train_df = curr_train_df.head(TRAIN_SAMPLES)
        cumulative_eval_df = cumulative_eval_df.head(EVAL_SAMPLES)
    
    # Prepare datasets
    curr_train = GeoCoordTextDataset(curr_train_df, processor)
    curr_eval = GeoCoordTextDataset(cumulative_eval_df, processor)

    
    # Free memory
    torch.cuda.empty_cache()
    gc.collect()

    logger.info(f"Training on {len(curr_train)} samples ({level}), evaluating on {len(curr_eval)}")
    
    logger.info(f"{level} eval: {len(cumulative_eval_df)} samples, first image: {cumulative_eval_df.iloc[0]['image_path']}")
    logger.info(f"{level} eval difficulties: {cumulative_eval_df['locatability_value'].value_counts().to_dict()}")
    # load model weights
    if checkpoint_path is not None:
        
        logger.info(f"Loading model weights from checkpoint: {checkpoint_path}")
        
        model = AutoModelForImageTextToText.from_pretrained(
            checkpoint_path,
            quantization_config=bnb_cfg,
            device_map=device_map,
            dtype=torch.bfloat16 if USE_BF16 else torch.float32,
        )

        model.resize_token_embeddings(len(processor.tokenizer))
        embedding_size = model.get_input_embeddings().weight.shape[0]

        if GRADIENT_CHECKPOINTING:
            model.gradient_checkpointing_enable()
        trainer.model = model

    # Update trainer datasets
    trainer.train_dataset = curr_train 
    trainer.eval_dataset = curr_eval

    # Reset state
    trainer.state.epoch = 0
    trainer.state.global_step = 0
    trainer.state.log_history = []
    trainer.state.best_metric = None 
    trainer.state.best_model_checkpoint = None

    # Reset num_train_epochs just in case
    trainer.args.num_train_epochs = NUM_EPOCHS
    trainer.train()


    # Manual evaluation at stage boundary
    logger.info(f"Evaluating {level} stage...")
    metrics = trainer.evaluate()
    logger.info(f"Stage {level} evaluation metrics:\n{metrics}")

    # Save checkpoint
    checkpoint_path = os.path.join(SAVE_DIR, f"{level}_checkpoint")
    os.makedirs(checkpoint_path, exist_ok=True)
    trainer.save_model(checkpoint_path)
    # trainer.state.save_to_json(os.path.join(checkpoint_path, "trainer_state.json"))
    logger.info(f"Checkpoint and state saved to: {checkpoint_path}")

# ============================================================================
# Final Model Save
# ============================================================================
logger.info("Training complete.")
trainer.save_model(os.path.join(SAVE_DIR, "final_model"))
logger.info(f"Model saved to {SAVE_DIR}/final_model")

# Cleanup DDP
if dist.is_initialized():
    dist.destroy_process_group()


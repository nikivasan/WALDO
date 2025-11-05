import os

# ============================================================================
# Paths
# ============================================================================
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
CSV_PATH = "/home/hice1/nvasan7/scratch/WALDO/datasets/gsv-csv/gsv_30k_balanced.csv"
IMAGE_DIR = "/home/hice1/nvasan7/scratch/WALDO/datasets/gsv-img"
SAVE_DIR = "/home/hice1/nvasan7/scratch/WALDO/finetune/v2/qwen2_gsv_checkpoints"
HOME_DIR = "/home/hice1/nvasan7/scratch/WALDO/finetune/v2"

# Ensure directories exist
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(HOME_DIR, exist_ok=True)

LOG_PATH = f"{HOME_DIR}/training_log.txt"

# ============================================================================
# Training Configuration
# ============================================================================

SAVE_STRATEGY = "epoch"
SAVE_TOTAL_LIMIT = 1 

TEST_MODE = False  

# Test mode settings 
if TEST_MODE:
    TRAIN_SAMPLES = 100
    EVAL_SAMPLES = 20
    NUM_EPOCHS = 2
    DIFFICULTY_LEVELS = ["easy", "medium"]
    BATCH_SIZE_TRAIN = 1
    BATCH_SIZE_EVAL = 1
    GRADIENT_ACCUMULATION_STEPS = 8
    LOGGING_STEPS = 1
    SAVE_STEPS = 25
    DEBUG_CALLBACK_FREQ = 10
    REPORT_TO = []
    # PUSH_TO_HUB = False
    # HUB_STRATEGY = "end"
else:
    # Production settings
    TRAIN_SAMPLES = None  
    EVAL_SAMPLES = None
    NUM_EPOCHS = 3
    DIFFICULTY_LEVELS = ["easy", "medium", "hard"]
    BATCH_SIZE_TRAIN = 8
    BATCH_SIZE_EVAL = 32
    GRADIENT_ACCUMULATION_STEPS = 1
    LOGGING_STEPS = 50
    SAVE_STEPS = 500
    DEBUG_CALLBACK_FREQ = 100
    REPORT_TO = []
    # PUSH_TO_HUB = False
    # HUB_STRATEGY = "end"
    # HF_HUB_MODEL_ID = "None"
    # HF_HUB_MODEL_ID = "nikivasan/qwen2_gsv_checkpoints"


# ============================================================================
# Model Configuration
# ============================================================================
# LoRA parameters
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.08
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj", 
    "gate_proj", "up_proj", "down_proj"
]

# Training hyperparameters
LEARNING_RATE = 3e-5
WARMUP_STEPS = 100 if not TEST_MODE else 10
MAX_NEW_TOKENS = 30  # For generation during evaluation

# ============================================================================
# Loss Function
# ============================================================================
HAVERSINE_WEIGHTED = False 
WEIGHTED_HAVERSINE = False
CE_ONLY = True

if HAVERSINE_WEIGHTED:
    TEMPERATURE = 1000.0
    BASE_WEIGHT = 0.1
    ALPHA = 0.7

# ============================================================================
# Hardware Configuration
# ============================================================================
USE_BF16 = True
USE_4BIT_QUANTIZATION = True
GRADIENT_CHECKPOINTING = False


# ============================================================================
# Evaluation Configuration
# ============================================================================
EVAL_BATCH_SIZE_GENERATION = 8  # Batch size for generating predictions during eval
DISTANCE_THRESHOLDS = [1, 25, 200, 750, 2500]  # km thresholds for accuracy metrics
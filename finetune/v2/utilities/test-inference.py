"""
Test script to verify the uploaded HuggingFace model works correctly
Tests on an image from your GSV dataset
"""
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
import re
from math import radians, cos, sin, asin, sqrt

# ============================================================================
# CONFIGURATION
# ============================================================================
MODEL_ID = "nikivasan/qwen25vl-geo-celoss"
TEST_IMAGE_PATH = "/storage/ice1/5/7/nvasan7/WALDO/datasets/gsv-img/waldo-custom-dataset_0/0.png"  

# Optional: If you know the ground truth coordinates, add them here
GROUND_TRUTH_LAT = 20.82488495242425  
GROUND_TRUTH_LON = -98.4995168750031

# Prompts (matching your training setup)
SYSTEM_PROMPT = (
    """
    You are an expert in image geolocation. Your task is to analyze images and predict the GPS coordinates (latitude, longitude) of where the image was taken.
    Base your geolocation on visual clues such as architecture style and building materials, vegetation and climate indicators, road signs, license plates, and language on signage.
    However, you must ONLY output the structured format. Do NOT provide explanations, reasoning, or descriptions.
    """
)

USER_PROMPT = (
    """
    Analyze this image and provide ONLY the GPS coordinates in decimal degrees using this exact format: (latitude, longitude). 
    Do not include additional text."""
)

# ============================================================================
# HELPER FUNCTION: Calculate Haversine Distance
# ============================================================================
def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees)
    Returns distance in kilometers
    """
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    
    # Radius of earth in kilometers
    r = 6371
    
    return c * r

def extract_coordinates(text):
    """
    Extract latitude and longitude from model output
    Returns (lat, lon) tuple or (None, None) if not found
    """
    # Try various patterns
    patterns = [
        r'\((\-?\d+\.?\d*),\s*(\-?\d+\.?\d*)\)',  # (lat, lon) format - your training format
        r'(\-?\d+\.?\d*)\s*,\s*(\-?\d+\.?\d*)',   # lat, lon
        r'(\-?\d+\.?\d*)\s*°?\s*N?,?\s*(\-?\d+\.?\d*)\s*°?\s*E?',
        r'latitude[:\s]+(\-?\d+\.?\d*)[,\s]+longitude[:\s]+(\-?\d+\.?\d*)',
        r'lat[:\s]+(\-?\d+\.?\d*)[,\s]+lon[:\s]+(\-?\d+\.?\d*)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                lat = float(match.group(1))
                lon = float(match.group(2))
                return lat, lon
            except:
                continue
    
    return None, None

# ============================================================================
# TEST 1: Load Model and Processor
# ============================================================================
print("="*70)
print("TEST 1: Loading model and processor from HuggingFace")
print("="*70)

try:
    print(f"\nLoading model: {MODEL_ID}")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    print("✅ Model loaded successfully!")
    
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        trust_remote_code=True
    )
    print("✅ Processor loaded successfully!")
    
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# ============================================================================
# TEST 2: Load Test Image from Dataset
# ============================================================================
print("\n" + "="*70)
print("TEST 2: Loading test image from dataset")
print("="*70)

try:
    image = Image.open(TEST_IMAGE_PATH)
    print(f"✅ Image loaded successfully!")
    print(f"   Path: {TEST_IMAGE_PATH}")
    print(f"   Size: {image.size}")
    print(f"   Mode: {image.mode}")
except Exception as e:
    print(f"❌ Failed to load image: {e}")
    print(f"   Make sure TEST_IMAGE_PATH is correct!")
    exit(1)

# ============================================================================
# TEST 3: Run Inference (with correct prompts)
# ============================================================================
print("\n" + "="*70)
print("TEST 3: Running inference with training prompts")
print("="*70)

try:
    # Prepare messages using YOUR training format
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": USER_PROMPT}
            ]
        }
    ]
    
    # Apply chat template
    text = processor.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    print("📝 Applied prompts:")
    print(f"   System: {SYSTEM_PROMPT[:80]}...")
    print(f"   User: {USER_PROMPT[:80]}...")
    
    # Prepare inputs
    print("\n🔄 Preparing inputs...")
    inputs = processor(
        text=[text], 
        images=[image], 
        return_tensors="pt"
    ).to(model.device)
    
    print("✅ Inputs prepared")
    print(f"   Input IDs shape: {inputs['input_ids'].shape}")
    print(f"   Pixel values shape: {inputs['pixel_values'].shape if 'pixel_values' in inputs else 'N/A'}")
    
    # Generate
    print("\n🔄 Generating prediction...")
    print("   This may take 10-30 seconds...")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            temperature=None,
            top_p=None
        )
    
    # Decode
    result = processor.batch_decode(
        outputs, 
        skip_special_tokens=True
    )[0]
    
    print("✅ Generation complete!")
    
except Exception as e:
    print(f"❌ Inference failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# ============================================================================
# TEST 4: Display and Parse Results
# ============================================================================
print("\n" + "="*70)
print("MODEL OUTPUT:")
print("="*70)
print(result)
print("="*70)

# Try to extract coordinates
pred_lat, pred_lon = extract_coordinates(result)

if pred_lat is not None and pred_lon is not None:
    print("\n" + "="*70)
    print("EXTRACTED COORDINATES:")
    print("="*70)
    print(f"Predicted Latitude:  {pred_lat:.4f}°")
    print(f"Predicted Longitude: {pred_lon:.4f}°")
    
    # If ground truth is provided, calculate error
    if GROUND_TRUTH_LAT is not None and GROUND_TRUTH_LON is not None:
        print("\n" + "="*70)
        print("COMPARISON WITH GROUND TRUTH:")
        print("="*70)
        print(f"Ground Truth Latitude:  {GROUND_TRUTH_LAT:.4f}°")
        print(f"Ground Truth Longitude: {GROUND_TRUTH_LON:.4f}°")
        
        distance_km = haversine_distance(
            GROUND_TRUTH_LAT, GROUND_TRUTH_LON,
            pred_lat, pred_lon
        )
        
        print(f"\n📍 Haversine Distance Error: {distance_km:.2f} km")
        
        if distance_km < 1:
            print("   ✅ Excellent prediction! (<1 km)")
        elif distance_km < 25:
            print("   ✅ Good prediction! (<25 km)")
        elif distance_km < 200:
            print("   ⚠️  Moderate error (<200 km)")
        elif distance_km < 750:
            print("   ⚠️  Large error (<750 km)")
        else:
            print("   ❌ Very large error (>750 km)")
else:
    print("\n⚠️  Could not extract coordinates from model output")
    print("   Expected format: (latitude, longitude)")
    print("   The model may not be following the training format correctly")

# ============================================================================
# TEST 5: Model Information
# ============================================================================
print("\n" + "="*70)
print("TEST 5: Model Information")
print("="*70)

try:
    print(f"Model dtype: {model.dtype}")
    print(f"Model device: {model.device}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: ~{total_params * 2 / 1e9:.2f} GB (bfloat16)")
    
except Exception as e:
    print(f"⚠️  Could not get model info: {e}")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*70)
print("✅ ALL TESTS COMPLETED!")
print("="*70)
print(f"\nYour model '{MODEL_ID}' has been tested!")
print(f"HuggingFace URL: https://huggingface.co/{MODEL_ID}")
print(f"\nGround Truth Location: {GROUND_TRUTH_LAT:.4f}°, {GROUND_TRUTH_LON:.4f}°")
print("(Approximate location: Mexico)")
print("\nYou can now use this model in your RAG pipeline with:")
print(f'  model = AutoModelForImageTextToText.from_pretrained("{MODEL_ID}")')
print("="*70)
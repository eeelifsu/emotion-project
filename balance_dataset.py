import os
import shutil
import random

CUSTOM_DIR = 'dataset'
FER_DIR = 'fer2013/train'
OUTPUT_DIR = 'dataset_balanced'
TARGET_COUNT = 800

# Map custom dataset classes (capitalized) to fer2013 classes (lowercase)
CLASS_MAPPING = {
    'Angry': 'angry',
    'Disgust': 'disgust',
    'Fear': 'fear',
    'Happy': 'happy',
    'Neutral': 'neutral',
    'Sad': 'sad',
    'Surprise': 'surprise'
}

if not os.path.exists(CUSTOM_DIR):
    print(f"Error: Custom dataset directory '{CUSTOM_DIR}' not found!")
    exit(1)

if not os.path.exists(FER_DIR):
    print(f"Error: FER2013 training directory '{FER_DIR}' not found!")
    exit(1)

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Starting hybrid dataset balancing process...")

for custom_class, fer_class in CLASS_MAPPING.items():
    custom_class_path = os.path.join(CUSTOM_DIR, custom_class)
    fer_class_path = os.path.join(FER_DIR, fer_class)
    output_class_path = os.path.join(OUTPUT_DIR, custom_class)
    
    os.makedirs(output_class_path, exist_ok=True)
    
    # 1. Get list of files in custom dataset class
    custom_files = []
    if os.path.exists(custom_class_path):
        custom_files = [f for f in os.listdir(custom_class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    custom_count = len(custom_files)
    print(f"\nClass '{custom_class}': Found {custom_count} images in custom dataset.")
    
    # Copy all custom files to the balanced directory
    for f in custom_files:
        src = os.path.join(custom_class_path, f)
        dst = os.path.join(output_class_path, f)
        shutil.copy2(src, dst)
        
    copied_custom = custom_count
    
    # 2. If we need more images, sample from FER2013
    if copied_custom < TARGET_COUNT:
        needed = TARGET_COUNT - copied_custom
        fer_files = []
        if os.path.exists(fer_class_path):
            fer_files = [f for f in os.listdir(fer_class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
        print(f"  Need {needed} more images. Sampling from FER2013 '{fer_class}' class (total available: {len(fer_files)})...")
        
        if len(fer_files) < needed:
            print(f"  Warning: Only {len(fer_files)} images available in FER2013 for {fer_class}. Copying all.")
            sampled_files = fer_files
        else:
            # Randomly sample images from FER2013
            sampled_files = random.sample(fer_files, needed)
            
        for f in sampled_files:
            src = os.path.join(fer_class_path, f)
            # Prefix filename to prevent naming collisions
            dst = os.path.join(output_class_path, f"fer_{f}")
            shutil.copy2(src, dst)
            
        print(f"  Successfully copied {len(sampled_files)} images from FER2013.")
    else:
        print(f"  Custom dataset already has {copied_custom} images. No sampling needed.")

    # Verify final count
    final_count = len(os.listdir(output_class_path))
    print(f"  Final balanced count for '{custom_class}': {final_count} images.")

print("\nHybrid dataset balancing complete! Saved to 'dataset_balanced' folder.")

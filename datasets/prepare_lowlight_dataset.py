#!/usr/bin/env python3
"""
Prepare Low-Light Dataset for DeblurLLGAN Training

This script restructures the low-light dataset to match the expected training format.
It creates paired images for low-light enhancement training.
"""

import os
import cv2
import numpy as np
import argparse
from pathlib import Path
import random
from tqdm import tqdm

def create_lowlight_pairs(input_dir, output_dir, num_pairs=1000, target_size=(256, 256)):
    """
    Create paired low-light images for training.
    
    Args:
        input_dir: Directory containing low-light images
        output_dir: Output directory for paired images
        num_pairs: Number of image pairs to create
        target_size: Target size for images (width, height)
    """
    
    # Create output directories
    lowlight_dir = os.path.join(output_dir, 'lowlight')
    normal_dir = os.path.join(output_dir, 'normal')
    
    os.makedirs(lowlight_dir, exist_ok=True)
    os.makedirs(normal_dir, exist_ok=True)
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(input_dir).glob(f'*{ext}'))
        image_files.extend(Path(input_dir).glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images in {input_dir}")
    
    # Limit number of pairs
    num_pairs = min(num_pairs, len(image_files))
    selected_files = random.sample(image_files, num_pairs)
    
    print(f"Creating {num_pairs} image pairs...")
    
    for i, img_path in enumerate(tqdm(selected_files)):
        try:
            # Read image
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            # Resize image
            img = cv2.resize(img, target_size)
            
            # Create low-light version (input)
            lowlight_img = create_lowlight_version(img)
            
            # Save paired images
            base_name = f"{i+1:06d}"
            
            # Save low-light version (input)
            lowlight_path = os.path.join(lowlight_dir, f"{base_name}.png")
            cv2.imwrite(lowlight_path, lowlight_img)
            
            # Save normal version (target)
            normal_path = os.path.join(normal_dir, f"{base_name}.png")
            cv2.imwrite(normal_path, img)
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    print(f"Created {num_pairs} image pairs in {output_dir}")

def create_lowlight_version(img, gamma_range=(0.3, 0.8), brightness_range=(0.3, 0.7)):
    """
    Create a low-light version of an image.
    
    Args:
        img: Input image
        gamma_range: Range for gamma correction (lower = darker)
        brightness_range: Range for brightness adjustment
    
    Returns:
        Low-light version of the image
    """
    # Convert to float
    img_float = img.astype(np.float32) / 255.0
    
    # Apply random gamma correction
    gamma = random.uniform(*gamma_range)
    img_gamma = np.power(img_float, gamma)
    
    # Apply random brightness adjustment
    brightness = random.uniform(*brightness_range)
    img_bright = img_gamma * brightness
    
    # Add some noise to simulate low-light conditions
    noise = np.random.normal(0, 0.02, img_bright.shape)
    img_noisy = img_bright + noise
    
    # Clip values
    img_noisy = np.clip(img_noisy, 0, 1)
    
    # Convert back to uint8
    img_lowlight = (img_noisy * 255).astype(np.uint8)
    
    return img_lowlight

def create_test_pairs(test_dir, output_dir, target_size=(256, 256)):
    """
    Create test pairs from LIME and DICM datasets.
    
    Args:
        test_dir: Directory containing test images
        output_dir: Output directory for test pairs
        target_size: Target size for images
    """
    
    # Create test output directories
    test_lowlight_dir = os.path.join(output_dir, 'test_lowlight')
    test_normal_dir = os.path.join(output_dir, 'test_normal')
    
    os.makedirs(test_lowlight_dir, exist_ok=True)
    os.makedirs(test_normal_dir, exist_ok=True)
    
    # Process LIME dataset
    lime_dir = os.path.join(test_dir, 'LIME')
    if os.path.exists(lime_dir):
        print("Processing LIME dataset...")
        process_test_dataset(lime_dir, test_lowlight_dir, test_normal_dir, target_size, 'lime')
    
    # Process DICM dataset
    dicm_dir = os.path.join(test_dir, 'DICM')
    if os.path.exists(dicm_dir):
        print("Processing DICM dataset...")
        process_test_dataset(dicm_dir, test_lowlight_dir, test_normal_dir, target_size, 'dicm')

def process_test_dataset(dataset_dir, lowlight_dir, normal_dir, target_size, prefix):
    """
    Process a test dataset (LIME or DICM).
    """
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(dataset_dir).glob(f'*{ext}'))
        image_files.extend(Path(dataset_dir).glob(f'*{ext.upper()}'))
    
    for i, img_path in enumerate(tqdm(image_files)):
        try:
            # Read image
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            # Resize image
            img = cv2.resize(img, target_size)
            
            # Create low-light version
            lowlight_img = create_lowlight_version(img)
            
            # Save paired images
            base_name = f"{prefix}_{i+1:03d}"
            
            # Save low-light version (input)
            lowlight_path = os.path.join(lowlight_dir, f"{base_name}.png")
            cv2.imwrite(lowlight_path, lowlight_img)
            
            # Save normal version (target)
            normal_path = os.path.join(normal_dir, f"{base_name}.png")
            cv2.imwrite(normal_path, img)
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

def main():
    parser = argparse.ArgumentParser(description='Prepare Low-Light Dataset for Training')
    parser.add_argument('--input_dir', type=str, default='datasets/low-light-data/train_data',
                       help='Input directory containing low-light images')
    parser.add_argument('--test_dir', type=str, default='datasets/low-light-data/test_data',
                       help='Input directory containing test images')
    parser.add_argument('--output_dir', type=str, default='datasets/low-light-data/processed',
                       help='Output directory for processed dataset')
    parser.add_argument('--num_pairs', type=int, default=1000,
                       help='Number of training image pairs to create')
    parser.add_argument('--width', type=int, default=256,
                       help='Target image width')
    parser.add_argument('--height', type=int, default=256,
                       help='Target image height')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Preparing Low-Light Dataset for Training")
    print("=" * 50)
    
    # Create training pairs
    if os.path.exists(args.input_dir):
        print(f"\nProcessing training data from: {args.input_dir}")
        create_lowlight_pairs(
            args.input_dir, 
            args.output_dir, 
            args.num_pairs, 
            (args.width, args.height)
        )
    else:
        print(f"Training directory not found: {args.input_dir}")
    
    # Create test pairs
    if os.path.exists(args.test_dir):
        print(f"\nProcessing test data from: {args.test_dir}")
        create_test_pairs(
            args.test_dir, 
            args.output_dir, 
            (args.width, args.height)
        )
    else:
        print(f"Test directory not found: {args.test_dir}")
    
    print("\nDataset preparation completed!")
    print(f"Output directory: {args.output_dir}")
    print("\nDirectory structure:")
    print(f"  {args.output_dir}/")
    print(f"  ├── lowlight/          # Low-light images (input)")
    print(f"  ├── normal/            # Normal images (target)")
    print(f"  ├── test_lowlight/     # Test low-light images")
    print(f"  └── test_normal/       # Test normal images")
    
    print(f"\nTo train with this dataset, use:")
    print(f"python train.py --dataroot {args.output_dir} --name lowlight_experiment")

if __name__ == '__main__':
    main() 
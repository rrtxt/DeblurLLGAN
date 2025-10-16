#!/usr/bin/env python3
"""
Prepare Real Low-Light Dataset for DeblurLLGAN Training

This script analyzes the existing low-light dataset to separate bright and dark images,
then creates proper training pairs from the real data.
"""

import os
import cv2
import numpy as np
import argparse
from pathlib import Path
import random
from tqdm import tqdm
from sklearn.cluster import KMeans

def analyze_image_brightness(img):
    """
    Analyze the brightness of an image.
    
    Args:
        img: Input image (BGR format)
    
    Returns:
        dict: Brightness metrics
    """
    # Convert to LAB color space for better brightness analysis
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]  # L channel represents lightness
    
    # Calculate various brightness metrics
    mean_brightness = np.mean(l_channel)
    median_brightness = np.median(l_channel)
    std_brightness = np.std(l_channel)
    
    # Calculate histogram-based metrics
    hist = cv2.calcHist([l_channel], [0], None, [256], [0, 256])
    hist_norm = hist.flatten() / hist.sum()
    
    # Calculate percentiles
    p25 = np.percentile(l_channel, 25)
    p75 = np.percentile(l_channel, 75)
    
    # Calculate brightness score (weighted combination)
    brightness_score = (0.4 * mean_brightness + 
                       0.3 * median_brightness + 
                       0.2 * p75 + 
                       0.1 * (p75 - p25))
    
    return {
        'mean': mean_brightness,
        'median': median_brightness,
        'std': std_brightness,
        'p25': p25,
        'p75': p75,
        'score': brightness_score,
        'histogram': hist_norm
    }

def classify_images_by_brightness(image_files, target_size=(256, 256), num_clusters=2):
    """
    Classify images into bright and dark categories using clustering.
    
    Args:
        image_files: List of image file paths
        target_size: Target size for analysis
        num_clusters: Number of clusters (2 for bright/dark)
    
    Returns:
        tuple: (bright_images, dark_images)
    """
    print("Analyzing image brightness...")
    
    brightness_scores = []
    valid_images = []
    
    for img_path in tqdm(image_files):
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            # Resize for consistent analysis
            img = cv2.resize(img, target_size)
            
            # Analyze brightness
            metrics = analyze_image_brightness(img)
            brightness_scores.append(metrics['score'])
            valid_images.append(img_path)
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    if len(brightness_scores) < num_clusters:
        print(f"Not enough images for clustering. Found {len(brightness_scores)} images.")
        return [], []
    
    # Use K-means clustering to separate bright and dark images
    brightness_array = np.array(brightness_scores).reshape(-1, 1)
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(brightness_array)
    
    # Determine which cluster is bright and which is dark
    cluster_means = kmeans.cluster_centers_.flatten()
    bright_cluster = np.argmax(cluster_means)
    dark_cluster = np.argmin(cluster_means)
    
    # Separate images
    bright_images = [valid_images[i] for i in range(len(valid_images)) if clusters[i] == bright_cluster]
    dark_images = [valid_images[i] for i in range(len(valid_images)) if clusters[i] == dark_cluster]
    
    print(f"Classified {len(bright_images)} bright images and {len(dark_images)} dark images")
    print(f"Bright cluster mean: {cluster_means[bright_cluster]:.2f}")
    print(f"Dark cluster mean: {cluster_means[dark_cluster]:.2f}")
    
    return bright_images, dark_images

def create_training_pairs(bright_images, dark_images, output_dir, target_size=(256, 256), 
                         max_pairs=None, balance_ratio=1.0):
    """
    Create training pairs from bright and dark images.
    
    Args:
        bright_images: List of bright image paths
        dark_images: List of dark image paths
        output_dir: Output directory
        target_size: Target image size
        max_pairs: Maximum number of pairs to create
        balance_ratio: Ratio of bright->dark vs dark->bright pairs
    """
    
    # Create output directories
    trainA_dir = os.path.join(output_dir, 'trainA')  # Input images
    trainB_dir = os.path.join(output_dir, 'trainB')  # Target images
    
    os.makedirs(trainA_dir, exist_ok=True)
    os.makedirs(trainB_dir, exist_ok=True)
    
    # Determine number of pairs
    if max_pairs is None:
        max_pairs = min(len(bright_images), len(dark_images))
    
    # Calculate pair distribution
    bright_to_dark_pairs = int(max_pairs * balance_ratio / (1 + balance_ratio))
    dark_to_bright_pairs = max_pairs - bright_to_dark_pairs
    
    print(f"Creating {bright_to_dark_pairs} bright->dark pairs and {dark_to_bright_pairs} dark->bright pairs")
    
    pair_count = 0
    
    # Create bright->dark pairs (low-light enhancement)
    if bright_to_dark_pairs > 0:
        print("Creating bright->dark pairs (low-light enhancement)...")
        num_bright = min(bright_to_dark_pairs, len(bright_images))
        num_dark = min(bright_to_dark_pairs, len(dark_images))
        
        selected_bright = random.sample(bright_images, num_bright)
        selected_dark = random.sample(dark_images, num_dark)
        
        for i in range(min(num_bright, num_dark)):
            try:
                # Read images
                bright_img = cv2.imread(str(selected_bright[i]))
                dark_img = cv2.imread(str(selected_dark[i]))
                
                if bright_img is None or dark_img is None:
                    continue
                
                # Resize images
                bright_img = cv2.resize(bright_img, target_size)
                dark_img = cv2.resize(dark_img, target_size)
                
                # Save pair
                base_name = f"{pair_count+1:06d}"
                
                # Input: bright image, Target: dark image (for low-light enhancement)
                input_path = os.path.join(trainA_dir, f"{base_name}.png")
                target_path = os.path.join(trainB_dir, f"{base_name}.png")
                
                cv2.imwrite(input_path, bright_img)
                cv2.imwrite(target_path, dark_img)
                
                pair_count += 1
                
            except Exception as e:
                print(f"Error creating pair {i}: {e}")
                continue
    
    # Create dark->bright pairs (brightness enhancement)
    if dark_to_bright_pairs > 0:
        print("Creating dark->bright pairs (brightness enhancement)...")
        num_dark = min(dark_to_bright_pairs, len(dark_images))
        num_bright = min(dark_to_bright_pairs, len(bright_images))
        
        selected_dark = random.sample(dark_images, num_dark)
        selected_bright = random.sample(bright_images, num_bright)
        
        for i in range(min(num_dark, num_bright)):
            try:
                # Read images
                dark_img = cv2.imread(str(selected_dark[i]))
                bright_img = cv2.imread(str(selected_bright[i]))
                
                if dark_img is None or bright_img is None:
                    continue
                
                # Resize images
                dark_img = cv2.resize(dark_img, target_size)
                bright_img = cv2.resize(bright_img, target_size)
                
                # Save pair
                base_name = f"{pair_count+1:06d}"
                
                # Input: dark image, Target: bright image (for brightness enhancement)
                input_path = os.path.join(trainA_dir, f"{base_name}.png")
                target_path = os.path.join(trainB_dir, f"{base_name}.png")
                
                cv2.imwrite(input_path, dark_img)
                cv2.imwrite(target_path, bright_img)
                
                pair_count += 1
                
            except Exception as e:
                print(f"Error creating pair {i}: {e}")
                continue
    
    print(f"Created {pair_count} training pairs")

def create_test_pairs(test_dir, output_dir, target_size=(256, 256)):
    """
    Create test pairs from LIME and DICM datasets.
    
    Args:
        test_dir: Directory containing test images
        output_dir: Output directory for test pairs
        target_size: Target image size
    """
    
    # Create test directories
    testA_dir = os.path.join(output_dir, 'testA')
    testB_dir = os.path.join(output_dir, 'testB')
    
    os.makedirs(testA_dir, exist_ok=True)
    os.makedirs(testB_dir, exist_ok=True)
    
    # Process LIME dataset
    lime_dir = os.path.join(test_dir, 'LIME')
    if os.path.exists(lime_dir):
        print("Processing LIME test dataset...")
        process_test_subset(lime_dir, testA_dir, testB_dir, target_size, 'lime')
    
    # Process DICM dataset
    dicm_dir = os.path.join(test_dir, 'DICM')
    if os.path.exists(dicm_dir):
        print("Processing DICM test dataset...")
        process_test_subset(dicm_dir, testA_dir, testB_dir, target_size, 'dicm')

def process_test_subset(dataset_dir, testA_dir, testB_dir, target_size, prefix):
    """
    Process a test subset (LIME or DICM).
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
            
            # For test data, we'll use the same image as both input and target
            # since these are real low-light images that need enhancement
            base_name = f"{prefix}_{i+1:03d}"
            
            # Save to testA (input)
            input_path = os.path.join(testA_dir, f"{base_name}.png")
            cv2.imwrite(input_path, img)
            
            # For testB, we'll create a slightly enhanced version as target
            # This is a simple enhancement - in practice, you might want to use
            # ground truth enhanced images if available
            enhanced_img = enhance_image_simple(img)
            target_path = os.path.join(testB_dir, f"{base_name}.png")
            cv2.imwrite(target_path, enhanced_img)
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

def enhance_image_simple(img):
    """
    Create a simple enhanced version of an image for testing.
    This is a basic enhancement - in practice, you'd want ground truth enhanced images.
    """
    # Convert to LAB
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    
    # Enhance L channel
    l_channel = lab[:, :, 0]
    enhanced_l = cv2.equalizeHist(l_channel)
    
    # Update L channel
    lab[:, :, 0] = enhanced_l
    
    # Convert back to BGR
    enhanced_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    return enhanced_img

def main():
    parser = argparse.ArgumentParser(description='Prepare Real Low-Light Dataset')
    parser.add_argument('--input_dir', type=str, default='datasets/low-light-data/train_data',
                       help='Input directory containing mixed brightness images')
    parser.add_argument('--test_dir', type=str, default='datasets/low-light-data/test_data',
                       help='Input directory containing test images')
    parser.add_argument('--output_dir', type=str, default='datasets/low-light-data/real_paired',
                       help='Output directory for paired dataset')
    parser.add_argument('--max_pairs', type=int, default=1000,
                       help='Maximum number of training pairs to create')
    parser.add_argument('--width', type=int, default=256,
                       help='Target image width')
    parser.add_argument('--height', type=int, default=256,
                       help='Target image height')
    parser.add_argument('--balance_ratio', type=float, default=1.0,
                       help='Ratio of bright->dark vs dark->bright pairs (1.0 = equal)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Preparing Real Low-Light Dataset")
    print("=" * 50)
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(args.input_dir).glob(f'*{ext}'))
        image_files.extend(Path(args.input_dir).glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"No images found in {args.input_dir}")
        return
    
    print(f"Found {len(image_files)} images in {args.input_dir}")
    
    # Classify images by brightness
    bright_images, dark_images = classify_images_by_brightness(
        image_files, 
        (args.width, args.height)
    )
    
    if not bright_images or not dark_images:
        print("Could not classify images into bright and dark categories")
        return
    
    # Create training pairs
    print(f"\nCreating training pairs...")
    create_training_pairs(
        bright_images, 
        dark_images, 
        args.output_dir, 
        (args.width, args.height),
        args.max_pairs,
        args.balance_ratio
    )
    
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
    print(f"  ├── trainA/            # Input images (mixed bright/dark)")
    print(f"  ├── trainB/            # Target images (mixed bright/dark)")
    print(f"  ├── testA/             # Test input images")
    print(f"  └── testB/             # Test target images")
    
    print(f"\nTo train with this dataset, use:")
    print(f"python train.py --dataroot {args.output_dir} --name lowlight_real_experiment")

if __name__ == '__main__':
    main() 
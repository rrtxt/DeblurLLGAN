import os
import numpy as np
import cv2
import argparse
from tqdm import tqdm

def process_images(img_fold_A, img_fold_B, img_fold_AB, num_imgs_to_process, use_AB_naming, prefix=None, split_name=None):
    """
    Processes and combines images from folder A and B into folder AB.
    """
    try:
        img_list = sorted(os.listdir(img_fold_A))
    except FileNotFoundError:
        print(f"Warning: Input directory not found at {img_fold_A}. Skipping.")
        return

    if use_AB_naming:
        img_list = [img_path for img_path in img_list if '_A.' in img_path]

    num_imgs = min(num_imgs_to_process, len(img_list))
    
    if split_name:
        print(f'Processing split = {split_name}, using {num_imgs}/{len(img_list)} images')
    else:
        print(f'Processing {num_imgs}/{len(img_list)} images')

    if not os.path.isdir(img_fold_AB):
        os.makedirs(img_fold_AB)

    for n in tqdm(range(num_imgs), desc=f"Split: {split_name or 'root'}"):
        name_A = img_list[n]
        path_A = os.path.join(img_fold_A, name_A)
        
        if use_AB_naming:
            name_B = name_A.replace('_A.', '_B.')
        else:
            name_B = name_A
            
        path_B = os.path.join(img_fold_B, name_B)
        
        if os.path.isfile(path_A) and os.path.isfile(path_B):
            if prefix:
                # Use prefix and a sequential number for the new filename
                _, extension = os.path.splitext(name_A)
                name_AB = f"{prefix}_{n:06d}{extension}"
            else:
                # Use original filename logic
                name_AB = name_A
                if use_AB_naming:
                    name_AB = name_AB.replace('_A.', '.')
                
            path_AB = os.path.join(img_fold_AB, name_AB)
            
            try:
                im_A = cv2.imread(path_A, cv2.IMREAD_COLOR)
                im_B = cv2.imread(path_B, cv2.IMREAD_COLOR)

                if im_A is None:
                    print(f"Warning: Could not read image A: {path_A}")
                    continue
                if im_B is None:
                    print(f"Warning: Could not read image B: {path_B}")
                    continue

                if im_A.shape[0] != im_B.shape[0]:
                    print(f"Warning: Image heights do not match for {name_A}. Resizing B to match A's height ({im_A.shape[0]}px).")
                    im_B = cv2.resize(im_B, (int(im_B.shape[1] * im_A.shape[0] / im_B.shape[0]), im_A.shape[0]))

                im_AB = np.concatenate([im_A, im_B], 1)
                cv2.imwrite(path_AB, im_AB)
            except Exception as e:
                print(f"Error processing {name_A}: {e}")
        else:
            if not os.path.isfile(path_A):
                print(f"Warning: Image A not found: {path_A}")
            if not os.path.isfile(path_B):
                print(f"Warning: Image B not found: {path_B}")


def main():
    parser = argparse.ArgumentParser('create image pairs')
    parser.add_argument('--fold_A', dest='fold_A', help='input directory for image A', type=str, default='../dataset/50kshoes_edges')
    parser.add_argument('--fold_B', dest='fold_B', help='input directory for image B', type=str, default='../dataset/50kshoes_jpg')
    parser.add_argument('--fold_AB', dest='fold_AB', help='output directory', type=str, default='../dataset/test_AB')
    parser.add_argument('--num_imgs', dest='num_imgs', help='number of images',type=int, default=1000000)
    parser.add_argument('--use_AB', dest='use_AB', help='if true: (0001_A, 0001_B) to (0001_AB)',action='store_true')
    parser.add_argument('--prefix', dest='prefix', help='optional prefix for output filenames (e.g., deblur)', type=str, default=None)
    args = parser.parse_args()

    for arg in vars(args):
        print('[%s] = ' % arg,  getattr(args, arg))

    try:
        potential_splits = sorted(os.listdir(args.fold_A))
    except FileNotFoundError:
        print(f"Error: Input directory not found at {args.fold_A}")
        return

    is_flat_directory = False
    if potential_splits:
        # Check if the first item is a file to determine if it's a flat directory
        first_item_path = os.path.join(args.fold_A, potential_splits[0])
        if os.path.isfile(first_item_path):
            is_flat_directory = True

    if is_flat_directory:
        print("Detected flat directory structure. Processing files directly...")
        process_images(args.fold_A, args.fold_B, args.fold_AB, args.num_imgs, args.use_AB, prefix=args.prefix)
    else:
        print("Detected directory with subfolders. Processing each subfolder...")
        splits = potential_splits
        for sp in splits:
            img_fold_A = os.path.join(args.fold_A, sp)
            img_fold_B = os.path.join(args.fold_B, sp)
            
            # Ensure we only process directories
            if os.path.isdir(img_fold_A):
                img_fold_AB = os.path.join(args.fold_AB, sp)
                process_images(img_fold_A, img_fold_B, img_fold_AB, args.num_imgs, args.use_AB, prefix=args.prefix, split_name=sp)
            else:
                print(f"Skipping '{sp}' as it is not a directory.")

    print('Done.')
    print(f"Combined images are saved in: {args.fold_AB}")


if __name__ == '__main__':
    main()

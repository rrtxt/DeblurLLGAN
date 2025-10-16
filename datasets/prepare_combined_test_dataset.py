import os
import argparse
import shutil
from pathlib import Path

from tqdm import tqdm


def ensure_dir(path: str) -> None:
	Path(path).mkdir(parents=True, exist_ok=True)


def list_images(folder: str):
	exts = {'.jpg', '.jpeg', '.png', '.bmp'}
	for name in sorted(os.listdir(folder)):
		if os.path.splitext(name)[1].lower() in exts:
			yield name


def copy_pair(src_a: str, src_b: str, dst_a: str, dst_b: str, index: int, prefix: str) -> None:
	name = f"{prefix}_{index:06d}"
	_, ext_a = os.path.splitext(src_a)
	_, ext_b = os.path.splitext(src_b)
	shutil.copy2(src_a, os.path.join(dst_a, name + ext_a))
	shutil.copy2(src_b, os.path.join(dst_b, name + ext_b))


def main():
	parser = argparse.ArgumentParser(description='Create combined test dataset (blur and low-light) into testA/testB')
	parser.add_argument('--blur_dir', type=str, required=True, help='Root of GoPro blur set, containing blur/images and sharp/images')
	parser.add_argument('--lowlight_dir', type=str, required=True, help='Root of low-light processed set, containing test_lowlight and test_normal')
	parser.add_argument('--out_dir', type=str, default='datasets/combined_datasets_test', help='Output root for combined test dataset')
	parser.add_argument('--max_per_set', type=int, default=1000000, help='Max pairs to take from each source set')
	args = parser.parse_args()

	# Inputs
	blur_a = os.path.join(args.blur_dir, 'blur', 'images')
	blur_b = os.path.join(args.blur_dir, 'sharp', 'images')
	low_a = os.path.join(args.lowlight_dir, 'test_lowlight')
	low_b = os.path.join(args.lowlight_dir, 'test_normal')

	# Outputs
	out_a = os.path.join(args.out_dir, 'testA')
	out_b = os.path.join(args.out_dir, 'testB')
	ensure_dir(out_a)
	ensure_dir(out_b)

	index = 0

	# Copy blur/sharp pairs
	if os.path.isdir(blur_a) and os.path.isdir(blur_b):
		blur_names = list(list_images(blur_a))
		sharp_names = set(list_images(blur_b))
		count = 0
		for name in tqdm(blur_names, desc='Copying blur/sharp pairs'):
			if count >= args.max_per_set:
				break
			if name in sharp_names:
				src_a = os.path.join(blur_a, name)
				src_b = os.path.join(blur_b, name)
				copy_pair(src_a, src_b, out_a, out_b, index, 'gopro')
				index += 1
				count += 1
	else:
		print(f"Warning: blur/sharp directories not found under {args.blur_dir}")

	# Copy lowlight/normal pairs
	if os.path.isdir(low_a) and os.path.isdir(low_b):
		low_names = list(list_images(low_a))
		norm_names = set(list_images(low_b))
		count = 0
		for name in tqdm(low_names, desc='Copying lowlight/normal pairs'):
			if count >= args.max_per_set:
				break
			if name in norm_names:
				src_a = os.path.join(low_a, name)
				src_b = os.path.join(low_b, name)
				copy_pair(src_a, src_b, out_a, out_b, index, 'low')
				index += 1
				count += 1
	else:
		print(f"Warning: low-light directories not found under {args.lowlight_dir}")

	print('\nDone.')
	print(f'Total pairs written: {index}')
	print(f'Output testA: {out_a}')
	print(f'Output testB: {out_b}')


if __name__ == '__main__':
	main()



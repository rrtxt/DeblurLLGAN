import time
import os
import torch
from options.test_options import TestOptions
from data.data_loader import CreateDataLoader
from models.models import create_model
from util.visualizer import Visualizer
from pdb import set_trace as st
from util import html
from util.metrics import PSNR, SSIM, MSE, MAP, RMSE
from PIL import Image


def main():
	opt = TestOptions().parse()
	# Honor provided nThreads; on Windows, default to 0 to avoid multiprocessing spawn issues
	if os.name == 'nt' and getattr(opt, 'nThreads', 0) > 0:
		opt.nThreads = 0
	opt.batchSize = 1  # test code only supports batchSize = 1
	opt.serial_batches = True  # no shuffle
	opt.no_flip = True  # no flip

	data_loader = CreateDataLoader(opt)
	dataset = data_loader.load_data()
	model = create_model(opt)
	visualizer = Visualizer(opt)
	# create website
	web_dir = os.path.join(opt.results_dir, opt.name, '%s_%s' % (opt.phase, opt.which_epoch))
	webpage = html.HTML(web_dir, 'Experiment = %s, Phase = %s, Epoch = %s' % (opt.name, opt.phase, opt.which_epoch))
	# test
	avgPSNR = 0.0
	avgSSIM = 0.0
	avgMSE = 0.0
	avgMAP = 0.0
	avgRMSE = 0.0
	counter = 0
	metrics_count = 0

	# Initialize metrics logging
	metrics_log = []

	def _to_4d_tensor(img):
		# Ensure a 4D torch tensor [B,C,H,W] in [0,1]
		if isinstance(img, torch.Tensor):
			t = img
		else:
			# img is numpy array HxWxC
			t = torch.from_numpy(img.transpose(2, 0, 1))
		t = t.float()
		if t.max() > 1.0:
			t = t / 255.0
		if t.dim() == 3:
			t = t.unsqueeze(0)
		return t

	for i, data in enumerate(dataset):
		if i >= opt.how_many:
			break
		counter = i
		model.set_input(data)
		model.test()
		visuals = model.get_current_visuals()
		
		# Always save visuals
		img_path = model.get_image_paths()
		print('process image... %s' % img_path)
		visualizer.save_images(webpage, visuals, img_path)
		
		# Calculate metrics only if ground truth is available
		# Support both keys used by different models
		real_key = 'real_B' if 'real_B' in visuals else ('Target_real_B' if 'Target_real_B' in visuals else None)
		fake_key = 'fake_B' if 'fake_B' in visuals else ('Stage3_Final_fake_B' if 'Stage3_Final_fake_B' in visuals else None)
		has_real_B = real_key is not None and visuals[real_key] is not None and fake_key is not None
		if has_real_B:
			fake_B = visuals[fake_key]
			real_B = visuals[real_key]
			
			# Convert to numpy arrays for metric calculations
			if isinstance(fake_B, torch.Tensor):
				fake_np = fake_B.detach().cpu().numpy()
			else:
				fake_np = fake_B
				
			if isinstance(real_B, torch.Tensor):
				real_np = real_B.detach().cpu().numpy()
			else:
				real_np = real_B
			
			# Calculate all metrics
			psnr_val = PSNR(fake_np, real_np)
			ssim_val = SSIM(_to_4d_tensor(fake_B), _to_4d_tensor(real_B))
			mse_val = MSE(fake_np, real_np)
			map_val = MAP(fake_np, real_np)
			rmse_val = RMSE(fake_np, real_np)
			
			# Accumulate metrics
			avgPSNR += psnr_val
			avgSSIM += ssim_val
			avgMSE += mse_val
			avgMAP += map_val
			avgRMSE += rmse_val
			metrics_count += 1
			
			# Log individual image metrics
			image_name = os.path.basename(img_path[0]) if img_path else f"image_{i}"
			metrics_log.append({
				'image': image_name,
				'PSNR': psnr_val,
				'SSIM': ssim_val,
				'MSE': mse_val,
				'MAP': map_val,
				'RMSE': rmse_val
			})
			print(f'  PSNR: {psnr_val:.4f}, SSIM: {ssim_val:.4f}, MSE: {mse_val:.4f}, MAP: {map_val:.4f}, RMSE: {rmse_val:.4f}')
	
	# Calculate average metrics
	if metrics_count > 0:
		avgPSNR /= metrics_count
		avgSSIM /= metrics_count
		avgMSE /= metrics_count
		avgMAP /= metrics_count
		avgRMSE /= metrics_count

	# Print average metrics
	if metrics_count > 0:
		print('\n=== AVERAGE METRICS ===')
		print(f'Average PSNR: {avgPSNR:.4f}')
		print(f'Average SSIM: {avgSSIM:.4f}')
		print(f'Average MSE: {avgMSE:.4f}')
		print(f'Average MAP: {avgMAP:.4f}')
		print(f'Average RMSE: {avgRMSE:.4f}')
	else:
		print('\nNo ground truth found; ran inference-only. Metrics were not computed.')

	## Save metrics to text file only if we computed them
	if metrics_count > 0:
		metrics_file = os.path.join(web_dir, 'metrics_log.txt')
		with open(metrics_file, 'w') as f:
			f.write(f'Experiment: {opt.name}\n')
			f.write(f'Phase: {opt.phase}\n')
			f.write(f'Epoch: {opt.which_epoch}\n')
			f.write(f'Total Images: {counter + 1}\n')
			f.write('=' * 50 + '\n\n')
			
			f.write('AVERAGE METRICS:\n')
			f.write(f'PSNR: {avgPSNR:.4f}\n')
			f.write(f'SSIM: {avgSSIM:.4f}\n')
			f.write(f'MSE: {avgMSE:.4f}\n')
			f.write(f'MAP: {avgMAP:.4f}\n')
			f.write(f'RMSE: {avgRMSE:.4f}\n\n')
			
			f.write('INDIVIDUAL IMAGE METRICS:\n')
			f.write('=' * 50 + '\n')
			for i, metrics in enumerate(metrics_log):
				f.write(f'Image {i+1}: {metrics["image"]}\n')
				f.write(f'  PSNR: {metrics["PSNR"]:.4f}\n')
				f.write(f'  SSIM: {metrics["SSIM"]:.4f}\n')
				f.write(f'  MSE: {metrics["MSE"]:.4f}\n')
				f.write(f'  MAP: {metrics["MAP"]:.4f}\n')
				f.write(f'  RMSE: {metrics["RMSE"]:.4f}\n')
				f.write('-' * 30 + '\n')

		print(f'\nMetrics saved to: {metrics_file}')

	webpage.save()


if __name__ == '__main__':
	main()

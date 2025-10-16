import os
import torch
from options.test_options import TestOptions
from data.data_loader import CreateDataLoader
from util.visualizer import Visualizer
from util import html
from collections import OrderedDict

from models.conditional_gan_model import ConditionalGAN
from util.metrics import PSNR, SSIM, MSE, MAP, RMSE


def maybe_compute_metrics(visuals):
	if 'Target_real_B' in visuals and visuals['Target_real_B'] is not None:
		fake_B = visuals['Stage3_Final_fake_B']
		real_B = visuals['Target_real_B']
		# If they are tensors, convert to numpy
		if isinstance(fake_B, torch.Tensor):
			fake_np = fake_B.detach().cpu().numpy()
		else:
			fake_np = fake_B
		if isinstance(real_B, torch.Tensor):
			real_np = real_B.detach().cpu().numpy()
		else:
			real_np = real_B
		return {
			'PSNR': PSNR(fake_np, real_np),
			'SSIM': SSIM(fake_B, real_B),
			'MSE': MSE(fake_np, real_np),
			'MAP': MAP(fake_np, real_np),
			'RMSE': RMSE(fake_np, real_np)
		}
	return None


def main():
	opt = TestOptions().parse()
	opt.nThreads = 1
	opt.batchSize = 1
	opt.serial_batches = True
	opt.no_flip = True
	# Force full model
	opt.model = 'conditional_gan'

	# Provide defaults for training-time args when running in test mode
	if not hasattr(opt, 'which_model_netDeblurG'):
		setattr(opt, 'which_model_netDeblurG', 'resnet_9blocks')
	if not hasattr(opt, 'ngf_deblur'):
		setattr(opt, 'ngf_deblur', 64)
	if not hasattr(opt, 'which_model_netLowLightG'):
		setattr(opt, 'which_model_netLowLightG', 'zero_dce_lowlight')
	if not hasattr(opt, 'ngf_ll'):
		setattr(opt, 'ngf_ll', 32)
	if not hasattr(opt, 'input_nc_image'):
		setattr(opt, 'input_nc_image', 6)
	if not hasattr(opt, 'output_nc_image'):
		setattr(opt, 'output_nc_image', 3)

	data_loader = CreateDataLoader(opt)
	dataset = data_loader.load_data()
	model = ConditionalGAN(opt)
	visualizer = Visualizer(opt)

	# Create website
	web_dir = os.path.join(opt.results_dir, opt.name, '%s_%s_full' % (opt.phase, opt.which_epoch))
	webpage = html.HTML(web_dir, 'Experiment = %s (full pipeline), Phase = %s, Epoch = %s' % (opt.name, opt.phase, opt.which_epoch))

	avg = {'PSNR': 0.0, 'SSIM': 0.0, 'MSE': 0.0, 'MAP': 0.0, 'RMSE': 0.0}
	count = 0
	metrics_log = []

	for i, data in enumerate(dataset):
		if i >= opt.how_many:
			break
		model.set_input(data)
		model.test()  # uses the forward sequence defined in ConditionalGAN.test
		visuals = model.get_current_visuals()
		img_path = model.get_image_paths()
		print('process image... %s' % img_path)
		visualizer.save_images(webpage, visuals, img_path)

		m = maybe_compute_metrics(visuals)
		if m is not None:
			for k in avg:
				avg[k] += m[k]
			count += 1
			image_name = os.path.basename(img_path[0]) if img_path else f"image_{i}"
			metrics_log.append(OrderedDict([('image', image_name)] + list(m.items())))

	# Save averages and per-image metrics if we computed any
	if count > 0:
		for k in avg:
			avg[k] /= count
		print('\n=== AVERAGE METRICS (full pipeline) ===')
		for k, v in avg.items():
			print(f'{k}: {v:.4f}')

		metrics_file = os.path.join(web_dir, 'metrics_log.txt')
		with open(metrics_file, 'w') as f:
			f.write(f'Experiment: {opt.name}\n')
			f.write(f'Phase: {opt.phase}\n')
			f.write(f'Epoch: {opt.which_epoch}\n')
			f.write(f'Total Images (with GT): {count}\n')
			f.write('=' * 50 + '\n\n')
			f.write('AVERAGE METRICS (full pipeline):\n')
			for k, v in avg.items():
				f.write(f'{k}: {v:.4f}\n')
			f.write('\nINDIVIDUAL IMAGE METRICS:\n')
			f.write('=' * 50 + '\n')
			for i, m in enumerate(metrics_log):
				f.write(f'Image {i+1}: {m["image"]}\n')
				for k in ['PSNR', 'SSIM', 'MSE', 'MAP', 'RMSE']:
					f.write(f'  {k}: {m[k]:.4f}\n')
				f.write('-' * 30 + '\n')
		print(f'\nMetrics saved to: {metrics_file}')
	else:
		print('\nNo ground truth found; ran inference-only. Metrics were not computed (full pipeline).')

	webpage.save()


if __name__ == '__main__':
	main()



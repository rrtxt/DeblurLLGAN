import torch
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
from math import exp
import math

def gaussian(window_size, sigma):
	gauss = torch.Tensor([exp(-(x - window_size/2)**2/float(2*sigma**2)) for x in range(window_size)])
	return gauss/gauss.sum()

def create_window(window_size, channel, dtype, device):
	_1D_window = gaussian(window_size, 1.5).unsqueeze(1).to(dtype=dtype, device=device)
	_2D_window = _1D_window.mm(_1D_window.t()).to(dtype=torch.float32).unsqueeze(0).unsqueeze(0)
	window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
	return window

def SSIM(img1, img2):
	(_, channel, _, _) = img1.size()
	window_size = 11
	window = create_window(window_size, channel, img1.dtype, img1.device)
	mu1 = F.conv2d(img1, window, padding = window_size//2, groups = channel)
	mu2 = F.conv2d(img2, window, padding = window_size//2, groups = channel)

	mu1_sq = mu1.pow(2)
	mu2_sq = mu2.pow(2)
	mu1_mu2 = mu1*mu2

	sigma1_sq = F.conv2d(img1*img1, window, padding = window_size//2, groups = channel) - mu1_sq
	sigma2_sq = F.conv2d(img2*img2, window, padding = window_size//2, groups = channel) - mu2_sq
	sigma12 = F.conv2d(img1*img2, window, padding = window_size//2, groups = channel) - mu1_mu2

	C1 = 0.01**2
	C2 = 0.03**2

	ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
	return ssim_map.mean()
	
def PSNR(img1, img2):
	mse = np.mean( (img1/255. - img2/255.) ** 2 )
	if mse == 0:
		return 100
	PIXEL_MAX = 1
	return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))

def RMSE(img1, img2):
	mse = np.mean( (img1/255. - img2/255.) ** 2 )
	return math.sqrt(mse)

def MSE(img1, img2):
	"""Calculate Mean Squared Error between two images"""
	if isinstance(img1, torch.Tensor):
		img1 = img1.detach().cpu().numpy()
	if isinstance(img2, torch.Tensor):
		img2 = img2.detach().cpu().numpy()
	
	# Ensure images are in the same format (0-1 range)
	if img1.max() > 1.0:
		img1 = img1 / 255.0
	if img2.max() > 1.0:
		img2 = img2 / 255.0
	
	mse = np.mean((img1 - img2) ** 2)
	return mse

def MAP(img1, img2, threshold=0.5):
	"""
	Calculate Mean Average Precision for image quality assessment
	This is a simplified MAP calculation for image comparison
	"""
	if isinstance(img1, torch.Tensor):
		img1 = img1.detach().cpu().numpy()
	if isinstance(img2, torch.Tensor):
		img2 = img2.detach().cpu().numpy()
	
	# Ensure images are in the same format (0-1 range)
	if img1.max() > 1.0:
		img1 = img1 / 255.0
	if img2.max() > 1.0:
		img2 = img2 / 255.0
	
	# Calculate pixel-wise differences
	diff = np.abs(img1 - img2)
	
	# Create binary mask based on threshold
	binary_mask = (diff <= threshold).astype(np.float32)
	
	# Calculate precision for each pixel
	precision = np.mean(binary_mask)
	
	return precision
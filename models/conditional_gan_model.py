import numpy as np
import torch
import os
from collections import OrderedDict
from torch.autograd import Variable
import util.util as util
from util.image_pool import ImagePool
from .base_model import BaseModel
from . import networks
import torch.nn as nn
from . import losses
from .losses import L_spa, L_exp, L_color, L_TV
import itertools

try:
	xrange          # Python2
except NameError:
	xrange = range  # Python 3

class ConditionalGAN(BaseModel):
	def name(self):
		return 'ConditionalGANModel_TripleGenerator'

	def __init__(self, opt):
		super(ConditionalGAN, self).__init__(opt)
		self.isTrain = opt.isTrain
		# define tensors
		self.input_A = self.Tensor(opt.batchSize, opt.input_nc,  opt.fineSize, opt.fineSize)
		self.input_B = self.Tensor(opt.batchSize, opt.output_nc, opt.fineSize, opt.fineSize)

		# load/define networks
		use_parallel = not opt.gan_type == 'wgan-gp'
		print("Use Parallel = ", "True" if use_parallel else "False")

		self.netDeblurG = networks.define_G(
			opt.input_nc, opt.output_nc,
			opt.ngf_deblur, opt.which_model_netDeblurG, opt.norm,
			not opt.no_dropout, self.gpu_ids, use_parallel, opt.learn_residual
		)

		self.netLowLightG = networks.define_G(
			opt.input_nc, opt.output_nc,
			opt.ngf_ll, opt.which_model_netLowLightG, opt.norm,
			not opt.no_dropout, self.gpu_ids, use_parallel, opt.learn_residual
		)

		self.netImageG = networks.define_G(
			opt.input_nc_image, opt.output_nc_image,
			opt.ngf, opt.which_model_netG, opt.norm,
			not opt.no_dropout, self.gpu_ids, use_parallel, opt.learn_residual
		)
		
		if self.isTrain:
			use_sigmoid = opt.gan_type == 'gan'
			self.netD = networks.define_D(
				opt.output_nc, opt.ndf, opt.which_model_netD,
				opt.n_layers_D, opt.norm, use_sigmoid, self.gpu_ids, use_parallel
			)
		if not self.isTrain or opt.continue_train:
			self.load_network(self.netDeblurG, 'DeblurG', opt.which_epoch)
			self.load_network(self.netLowLightG, 'LowLightG', opt.which_epoch)
			self.load_network(self.netImageG, 'ImageG', opt.which_epoch)
			if self.isTrain:
				self.load_network(self.netD, 'D', opt.which_epoch)

		if self.isTrain:
			self.fake_AB_pool = ImagePool(opt.pool_size)
			self.old_lr = opt.lr

			self.optimizer_G = torch.optim.Adam(
				itertools.chain(self.netDeblurG.parameters(), self.netLowLightG.parameters(), self.netImageG.parameters()),
				lr=opt.lr, betas=(opt.beta1, 0.999)
			)
			self.optimizer_D = torch.optim.Adam(self.netD.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
			
			self.criticUpdates = 5 if opt.gan_type == 'wgan-gp' else 1
			
			# define loss functions
			self.criterionDiscLoss, self.criterionContentLoss = losses.init_loss(opt, self.Tensor)
			self.criterionL1 = nn.L1Loss()

			# Initialize Zero-DCE specific losses if they are to be used
			# Make sure these class names match those in your losses.py
			self.L_spa = L_spa()
			# L_exp needs patch_size and mean_val (exposure_level_eval)
			# Add patch_size to options or use a default. Using 16 as a common default for Zero-DCE.
			patch_size_for_L_exp = getattr(opt, 'patch_size', 16) # Check if opt.patch_size exists, else default to 16
			self.L_exp = L_exp(patch_size_for_L_exp, opt.exposure_level_eval)
			self.L_col = L_color() # Assuming L_color is the class for color constancy loss
			self.L_tvA = L_TV() # Assuming L_TV is the class for illumination smoothness (A_curves)

		print('---------- Networks initialized -------------')
		networks.print_network(self.netDeblurG)
		networks.print_network(self.netLowLightG)
		networks.print_network(self.netImageG)
		if self.isTrain:
			networks.print_network(self.netD)
		print('-----------------------------------------------')

	def set_input(self, input):
		AtoB = self.opt.which_direction == 'AtoB'
		inputA = input['A' if AtoB else 'B']
		inputB = input['B' if AtoB else 'A']
		self.input_A.resize_(inputA.size()).copy_(inputA)
		self.input_B.resize_(inputB.size()).copy_(inputB)
		self.image_paths = input['A_paths' if AtoB else 'B_paths']

	def forward(self):
		self.real_A = Variable(self.input_A) # Input: blurry, low-light image
		
		# Stage 1: Deblurring
		self.deblurred_A = self.netDeblurG(self.real_A)

		# Stage 2: Low-Light Enhancement
		self.lowlight_enhanced_A1, self.lowlight_enhanced_A, self.A_curves = self.netLowLightG(self.real_A) 
		# If LowLightG should process deblurred_A: self.lowlight_enhanced_A, self.A_curves = self.netLowLightG(self.deblurred_A)

		# Stage 3: Concatenate features and generate final image
		# Concatenate along the channel dimension (dim=1)
		concatenated_features = torch.cat((self.deblurred_A, self.lowlight_enhanced_A1), 1)
		self.fake_B = self.netImageG(concatenated_features)

		self.real_B = Variable(self.input_B)

	# no backprop gradients
	def test(self):
		self.real_A = Variable(self.input_A, volatile=True)
		
		# Stage 1: Deblurring
		deblurred_A_test = self.netDeblurG(self.real_A)

		# Stage 2: Low-Light Enhancement
		lowlight_enhanced_A_test1, _, _ = self.netLowLightG(self.real_A) 
		# If LowLightG should process deblurred_A: use deblurred_A_test above

		# Stage 3: Concatenate features and generate final image
		concatenated_features_test = torch.cat((deblurred_A_test, lowlight_enhanced_A_test1), 1)
		self.fake_B = self.netImageG(concatenated_features_test) # Final output for test

		self.real_B = Variable(self.input_B, volatile=True)

	# get image paths
	def get_image_paths(self):
		return self.image_paths

	def backward_D(self):
		# fake_B should be detached from G's history for calculating D loss
		fake_B_for_D = self.fake_AB_pool.query(self.fake_B) # Use image pool

		# The DiscLoss variants from init_loss expect (netD, real_A, fake_B, real_B)
		self.loss_D = self.criterionDiscLoss.get_loss(self.netD, self.real_A, fake_B_for_D.detach(), self.real_B)
		self.loss_D.backward()

	def backward_G(self):
		# 1. GAN adversarial loss for the final output fake_B
		# self.loss_G_GAN = self.criterionGAN.get_g_loss(self.netD, self.real_B, self.fake_B) # Old call
		# The DiscLoss variants from init_loss expect (netD, real_A, fake_B)
		self.loss_G_GAN = self.criterionDiscLoss.get_g_loss(self.netD, self.real_A, self.fake_B)

		# 2. L1 reconstruction loss for the final output (ImageG)
		# Original was: self.loss_G_Content = self.contentLoss.get_loss(self.fake_B, self.real_B) * self.opt.lambda_A
		self.loss_G_L1_ImageG = self.criterionL1(self.fake_B, self.real_B) * self.opt.lambda_A # lambda_A from train_options

		# 3. L1 reconstruction loss for the DeblurG output
		# Assuming real_B (sharp, well-lit) is the target for deblurring as well.
		self.loss_G_L1_Deblur = self.criterionL1(self.deblurred_A, self.real_B) * self.opt.lambda_DeblurLoss

		# 4. Loss for LowLightG output
		# Option A: Simple L1 loss against real_B
		# self.loss_G_L1_LL = self.criterionL1(self.lowlight_enhanced_A, self.real_B) * self.opt.lambda_LLLoss

		# Option B: Zero-DCE specific losses (requires L_spa, L_exp, L_col, L_tvA to be initialized in __init__)
		self.loss_ll_spa = torch.mean(self.L_spa(self.lowlight_enhanced_A, self.real_A))
		self.loss_ll_exp = torch.mean(self.L_exp(self.lowlight_enhanced_A))
		self.loss_ll_col = torch.mean(self.L_col(self.lowlight_enhanced_A))
		self.loss_ll_tvA = torch.mean(self.L_tvA(self.A_curves))
		self.loss_G_LL_ZeroDCE = (
		    self.loss_ll_spa * self.opt.lambda_LL_spa +
		    self.loss_ll_exp * self.opt.lambda_LL_exp +
		    self.loss_ll_col * self.opt.lambda_LL_col +
		    self.loss_ll_tvA * self.opt.lambda_LL_tvA
		) * self.opt.lambda_LLLoss # Overall weight for the sum of Zero-DCE losses

		# Total Generator Loss
		# If using L1 for LL:
		# self.loss_G = self.loss_G_GAN + self.loss_G_L1_ImageG + self.loss_G_L1_Deblur + self.loss_G_L1_LL

		# If using ZeroDCE for LL:
		self.loss_G = self.loss_G_GAN + self.loss_G_L1_ImageG + self.loss_G_L1_Deblur + self.loss_G_LL_ZeroDCE 

		self.loss_G.backward()

	def optimize_parameters(self):
		self.forward()

		for iter_d in xrange(self.criticUpdates):
			self.optimizer_D.zero_grad()
			self.backward_D()
			self.optimizer_D.step()

		self.optimizer_G.zero_grad()
		self.backward_G()
		self.optimizer_G.step()

	def get_current_errors(self):
		return OrderedDict([('G_GAN', self.loss_G_GAN.item()),
							('G_L1_ImageG', self.loss_G_L1_ImageG.item()),
							('G_L1_Deblur', self.loss_G_L1_Deblur.item()),
							('G_L1_LL', self.loss_G_LL_ZeroDCE.item()),
							('D_real+fake', self.loss_D.item())
							])

	def get_current_visuals(self):
		real_A_img = util.tensor2im(self.real_A.data)
		deblurred_A_img = util.tensor2im(self.deblurred_A.data)
		lowlight_enhanced_A_img = util.tensor2im(self.lowlight_enhanced_A.data)
		fake_B_img = util.tensor2im(self.fake_B.data)
		real_B_img = util.tensor2im(self.real_B.data)
		return OrderedDict([
		    ('Input_real_A', real_A_img),
		    ('Stage1_Deblurred_A', deblurred_A_img),
		    ('Stage2_LowLight_Enhanced_A', lowlight_enhanced_A_img),
		    ('Stage3_Final_fake_B', fake_B_img),
		    ('Target_real_B', real_B_img)
		])

	def save(self, label):
		self.save_network(self.netDeblurG, 'DeblurG', label, self.gpu_ids)
		self.save_network(self.netLowLightG, 'LowLightG', label, self.gpu_ids)
		self.save_network(self.netImageG, 'ImageG', label, self.gpu_ids)
		self.save_network(self.netD, 'D', label, self.gpu_ids)

	def update_learning_rate(self):
		lrd = self.opt.lr / self.opt.niter_decay
		lr = self.old_lr - lrd
		for param_group in self.optimizer_D.param_groups:
			param_group['lr'] = lr
		for param_group in self.optimizer_G.param_groups:
			param_group['lr'] = lr
		print('update learning rate: %f -> %f' % (self.old_lr, lr))
		self.old_lr = lr

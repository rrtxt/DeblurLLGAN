import torch
from torch.autograd import Variable
from collections import OrderedDict
import util.util as util
from .base_model import BaseModel
from . import networks


class TripleTestModel(BaseModel):
	def name(self):
		return 'TripleTestModel'

	def __init__(self, opt):
		assert(not opt.isTrain)
		super(TripleTestModel, self).__init__(opt)
		# Channels for the final image generator
		self.input_nc_image = getattr(opt, 'input_nc_image', 6)
		self.output_nc_image = getattr(opt, 'output_nc_image', 3)
		self.input_A = self.Tensor(opt.batchSize, opt.input_nc, opt.fineSize, opt.fineSize)

		# Stage toggles
		self.use_deblur_stage = getattr(opt, 'use_deblur_stage', True)
		self.use_lowlight_stage = getattr(opt, 'use_lowlight_stage', True)

		# Define and load DeblurG
		self.netDeblurG = networks.define_G(
			opt.input_nc, opt.output_nc,
			opt.ngf_deblur, opt.which_model_netDeblurG, opt.norm,
			not opt.no_dropout, self.gpu_ids, False, opt.learn_residual
		)
		# Define and load LowLightG
		self.netLowLightG = networks.define_G(
			opt.input_nc, opt.output_nc,
			opt.ngf_ll, opt.which_model_netLowLightG, opt.norm,
			not opt.no_dropout, self.gpu_ids, False, opt.learn_residual
		)
		# Define and load ImageG (final stage)
		self.netImageG = networks.define_G(
			self.input_nc_image, self.output_nc_image, opt.ngf,
			opt.which_model_netG, opt.norm, not opt.no_dropout, self.gpu_ids, False,
			opt.learn_residual
		)

		which_epoch = opt.which_epoch
		# Load checkpoints
		self.load_network(self.netDeblurG, 'DeblurG', which_epoch)
		self.load_network(self.netLowLightG, 'LowLightG', which_epoch)
		self.load_network(self.netImageG, 'ImageG', which_epoch)

		print('---------- Networks initialized -------------')
		networks.print_network(self.netDeblurG)
		networks.print_network(self.netLowLightG)
		networks.print_network(self.netImageG)
		print('---------------------------------------------')

	def set_input(self, input):
		# Supports both single and aligned datasets
		input_A = input['A']
		tmp = self.input_A.clone()
		tmp.resize_(input_A.size()).copy_(input_A)
		self.input_A = tmp
		self.image_paths = input.get('A_paths', [])

		# Optionally accept GT for visualization/metrics (aligned datasets)
		self.has_B = False
		if 'B' in input:
			self.input_B = input['B']
			self.has_B = True

	def _run_stages(self, real_A):
		# Stage 1: Deblurring
		if self.use_deblur_stage:
			deblurred_A = self.netDeblurG(real_A)
		else:
			deblurred_A = real_A

		# Stage 2: Low-light enhancement
		if self.use_lowlight_stage:
			# Many low-light nets (e.g., Zero-DCE variants) return multiple outputs
			ll_out = self.netLowLightG(real_A)
			if isinstance(ll_out, (list, tuple)) and len(ll_out) >= 1:
				lowlight_A_primary = ll_out[0]
			else:
				lowlight_A_primary = ll_out
		else:
			lowlight_A_primary = real_A

		return deblurred_A, lowlight_A_primary

	def test(self):
		with torch.no_grad():
			self.real_A = Variable(self.input_A)
			deblurred_A, lowlight_A = self._run_stages(self.real_A)

			# Prepare input to ImageG based on expected channels
			if self.input_nc_image == 6:
				# Concatenate two 3-channel tensors; if a stage is disabled, duplicate the available tensor
				img_g_input_left = deblurred_A if self.use_deblur_stage else self.real_A
				img_g_input_right = lowlight_A if self.use_lowlight_stage else img_g_input_left
				img_g_input = torch.cat((img_g_input_left, img_g_input_right), dim=1)
			else:
				# Fall back to a single stream; prefer deblurred then lowlight then original
				img_g_input = deblurred_A if self.use_deblur_stage else (lowlight_A if self.use_lowlight_stage else self.real_A)

			self.fake_B = self.netImageG(img_g_input)

	def get_image_paths(self):
		return self.image_paths

	def get_current_visuals(self):
		# Visualize first 3 channels if input had been expanded
		real_tensor = self.real_A
		if real_tensor.size(1) > 3:
			real_tensor = real_tensor[:, :3, :, :]
		input_real_A = util.tensor2im(real_tensor.data)
		fake_B = util.tensor2im(self.fake_B.data)
		vis = OrderedDict([
			('Input_real_A', input_real_A),
			('Stage3_Final_fake_B', fake_B)
		])
		# Optional: provide intermediate stages if they exist (compute again cheaply for visualization)
		with torch.no_grad():
			deb, ll = self._run_stages(self.real_A)
			if deb is not None:
				vis['Stage1_Deblurred_A'] = util.tensor2im(deb.data)
			if ll is not None:
				vis['Stage2_LowLight_Enhanced_A'] = util.tensor2im(ll.data)
		if getattr(self, 'has_B', False):
			real_B = util.tensor2im(self.input_B.data if hasattr(self.input_B, 'data') else self.input_B)
			vis['Target_real_B'] = real_B
		return vis



import torch
from torch.autograd import Variable
from collections import OrderedDict
import util.util as util
from .base_model import BaseModel
from . import networks


class ImageTestModel(BaseModel):
	def name(self):
		return 'ImageTestModel'

	def __init__(self, opt):
		assert(not opt.isTrain)
		super(ImageTestModel, self).__init__(opt)
		# Use image generator specific channels if provided
		self.input_nc_image = getattr(opt, 'input_nc_image', opt.input_nc)
		self.output_nc_image = getattr(opt, 'output_nc_image', opt.output_nc)
		self.input_A = self.Tensor(opt.batchSize, opt.input_nc, opt.fineSize, opt.fineSize)

		self.netImageG = networks.define_G(
			self.input_nc_image, self.output_nc_image, opt.ngf,
			opt.which_model_netG, opt.norm, not opt.no_dropout, self.gpu_ids, False,
			opt.learn_residual
		)
		which_epoch = opt.which_epoch
		self.load_network(self.netImageG, 'ImageG', which_epoch)

		print('---------- Network initialized -------------')
		networks.print_network(self.netImageG)
		print('---------------------------------------------')

	def set_input(self, input):
		# Works with SingleDataset ({'A': tensor, 'A_paths'}) and AlignedDataset ({'A': tensor, 'B': tensor, ...})
		input_A = input['A']
		tmp = self.input_A.clone()
		tmp.resize_(input_A.size()).copy_(input_A)
		# If ImageG expects 6 channels but input is 3, duplicate channels
		if tmp.size(1) == 3 and self.input_nc_image == 6:
			tmp = torch.cat([tmp, tmp], dim=1)
		self.input_A = tmp
		self.image_paths = input.get('A_paths', [])

		# Optionally accept GT for metrics when using aligned datasets
		self.has_B = False
		if 'B' in input:
			self.input_B = input['B']
			self.has_B = True

	def test(self):
		with torch.no_grad():
			self.real_A = Variable(self.input_A)
			self.fake_B = self.netImageG(self.real_A)

	def get_image_paths(self):
		return self.image_paths

	def get_current_visuals(self):
		# Avoid saving 6-channel tensors; visualize first 3 channels
		real_tensor = self.real_A
		if real_tensor.size(1) > 3:
			real_tensor = real_tensor[:, :3, :, :]
		real_A = util.tensor2im(real_tensor.data)
		fake_B = util.tensor2im(self.fake_B.data)
		vis = OrderedDict([
			('Input_real_A', real_A),
			('Stage3_Final_fake_B', fake_B)
		])
		if getattr(self, 'has_B', False):
			real_B = util.tensor2im(self.input_B.data if hasattr(self.input_B, 'data') else self.input_B)
			vis['Target_real_B'] = real_B
		return vis



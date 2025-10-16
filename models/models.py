from .conditional_gan_model import ConditionalGAN

def create_model(opt):
	model = None
	if opt.model == 'test':
		assert (opt.dataset_mode == 'single')
		from .test_model import TestModel
		model = TestModel( opt )
	elif opt.model == 'image_test':
		# supports both 'single' and 'aligned'
		from .image_test_model import ImageTestModel
		model = ImageTestModel( opt )
	elif opt.model == 'triple_test':
		from .triple_test_model import TripleTestModel
		model = TripleTestModel( opt )
	else:
		model = ConditionalGAN(opt)
	# model.initialize(opt)
	print("model [%s] was created" % (model.name()))
	return model

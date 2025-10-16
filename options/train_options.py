from .base_options import BaseOptions


class TrainOptions(BaseOptions):
	def initialize(self):
		BaseOptions.initialize(self)
		self.parser.add_argument('--display_freq', type=int, default=100, help='frequency of showing training results on screen')
		self.parser.add_argument('--print_freq', type=int, default=100, help='frequency of showing training results on console')
		self.parser.add_argument('--save_latest_freq', type=int, default=5000, help='frequency of saving the latest results')
		self.parser.add_argument('--save_epoch_freq', type=int, default=5, help='frequency of saving checkpoints at the end of epochs')
		self.parser.add_argument('--continue_train', action='store_true', help='continue training: load the latest model')
		self.parser.add_argument('--epoch_count', type=int, default=1, help='the starting epoch count, we save the model by <epoch_count>, <epoch_count>+<save_latest_freq>, ...')
		self.parser.add_argument('--phase', type=str, default='train', help='train, val, test, etc')
		self.parser.add_argument('--which_epoch', type=str, default='latest', help='which epoch to load? set to latest to use latest cached model')
		self.parser.add_argument('--niter', type=int, default=150, help='# of iter at starting learning rate')
		self.parser.add_argument('--niter_decay', type=int, default=150, help='# of iter to linearly decay learning rate to zero')
		self.parser.add_argument('--beta1', type=float, default=0.5, help='momentum term of adam')
		self.parser.add_argument('--lr', type=float, default=0.0001, help='initial learning rate for adam')
		self.parser.add_argument('--lambda_A', type=float, default=100.0, help='weight for cycle loss (A -> B -> A)')
		self.parser.add_argument('--lambda_B', type=float, default=10.0, help='weight for cycle loss (B -> A -> B)')
		self.parser.add_argument('--identity', type=float, default=0.0, help='use identity mapping. Setting identity other than 1 has an effect of scaling the weight of the identity mapping loss. For example, if the weight of the identity loss should be 10 times smaller than the weight of the reconstruction loss, please set optidentity = 0.1')
		self.parser.add_argument('--pool_size', type=int, default=50, help='the size of image buffer that stores previously generated images')
		self.parser.add_argument('--no_html', action='store_true', help='do not save intermediate training results to [opt.checkpoints_dir]/[opt.name]/web/')
		self.parser.add_argument('--which_model_netDeblurG', type=str, default='resnet_9blocks', help='selects model to use for netDeblurG')
		self.parser.add_argument('--which_model_netLowLightG', type=str, default='zero_dce_lowlight', help='selects model to use for netLowLightG')
		self.parser.add_argument('--ngf_deblur', type=int, default=64, help='# of gen filters in first conv layer for DeblurG')
		self.parser.add_argument('--ngf_ll', type=int, default=32, help='# of gen filters in first conv layer for LowLightG (typically fixed for ZeroDCE)')
		self.parser.add_argument('--input_nc_image', type=int, default=6, help='# of input image channels for ImageG')
		self.parser.add_argument('--output_nc_image', type=int, default=3, help='# of output image channels for ImageG')
		self.parser.add_argument('--lambda_L1', type=float, default=100.0, help='weight for L1 loss for the final output ImageG')
		self.parser.add_argument('--lambda_DeblurLoss', type=float, default=1.0, help='weight for DeblurGenerator\'s loss')
		self.parser.add_argument('--lambda_LLLoss', type=float, default=1.0, help='weight for LowLightGenerator\'s loss (overall weight for Zero-DCE losses)')
		self.parser.add_argument('--lambda_LL_spa', type=float, default=1.0, help='weight for Zero-DCE Spatial Consistency Loss')
		self.parser.add_argument('--lambda_LL_exp', type=float, default=10.0, help='weight for Zero-DCE Exposure Control Loss')
		self.parser.add_argument('--lambda_LL_col', type=float, default=5.0, help='weight for Zero-DCE Color Constancy Loss')
		self.parser.add_argument('--lambda_LL_tvA', type=float, default=200.0, help='weight for Zero-DCE Illumination Smoothness Loss (tvA)')
		self.parser.add_argument('--exposure_level_eval', type=float, default=0.6, help='target exposure level for Zero-DCE L_exp loss')
		
		# Enhanced logging options
		self.parser.add_argument('--log_dir', type=str, default=None, help='custom directory to save loss logs (default: checkpoints_dir/name/logs)')
		self.parser.add_argument('--save_csv', action='store_true', default=True, help='save loss logs in CSV format')
		self.parser.add_argument('--no_csv', action='store_true', help='disable CSV logging')
		self.parser.add_argument('--save_json', action='store_true', help='save loss logs in JSON format')
		self.parser.add_argument('--backup_logs', action='store_true', default=True, help='create backup copies of existing logs')
		self.parser.add_argument('--no_backup', action='store_true', help='disable log backup')
		
		self.isTrain = True

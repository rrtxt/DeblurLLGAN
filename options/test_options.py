from .base_options import BaseOptions


class TestOptions(BaseOptions):
    def initialize(self):
        BaseOptions.initialize(self)
        self.parser.add_argument('--ntest', type=int, default=float("inf"), help='# of test examples.')
        self.parser.add_argument('--results_dir', type=str, default='./results/', help='saves results here.')
        self.parser.add_argument('--aspect_ratio', type=float, default=1.0, help='aspect ratio of result images')
        self.parser.add_argument('--phase', type=str, default='test', help='train, val, test, etc')
        self.parser.add_argument('--which_epoch', type=str, default='latest', help='which epoch to load? set to latest to use latest cached model')
        self.parser.add_argument('--how_many', type=int, default=5000, help='how many test images to run')
        # Generator-specific overrides for testing
        self.parser.add_argument('--which_model_netDeblurG', type=str, default='resnet_9blocks', help='model for DeblurG at test time')
        self.parser.add_argument('--which_model_netLowLightG', type=str, default='zero_dce_lowlight', help='model for LowLightG at test time')
        self.parser.add_argument('--ngf_deblur', type=int, default=64, help='# gen filters for DeblurG at test time')
        self.parser.add_argument('--ngf_ll', type=int, default=32, help='# gen filters for LowLightG at test time')
        self.parser.add_argument('--input_nc_image', type=int, default=6, help='# input channels for ImageG at test time')
        self.parser.add_argument('--output_nc_image', type=int, default=3, help='# output channels for ImageG at test time')
        self.parser.add_argument('--use_deblur_stage', action='store_true', help='enable deblur stage in triple_test')
        self.parser.add_argument('--use_lowlight_stage', action='store_true', help='enable lowlight stage in triple_test')
        self.isTrain = False

"""SpiS-GAN 92aa9e9, with the additional logging field used by HiGAN."""
from . import fid_kid


def calculate_kid_fid(cfg, data_loader, generator, max_img_width, device):
    scores = fid_kid.calculate_kid_fid(cfg, data_loader, generator, max_img_width, device)
    return dict(FID=float(scores['FID']), KID=float(scores['KID']),
                KID_raw=float(scores['KID']) / 100)

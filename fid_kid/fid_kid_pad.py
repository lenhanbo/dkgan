"""Legacy imports for older analysis scripts. Scoring is handled by SpiS-GAN."""
from . import calculate_kid_fid
from .fid_kid import (InceptionV3, calculate_activation_statistics, calculate_frechet_distance,
                      get_activations, polynomial_mmd, polynomial_mmd_averages)


def prepare_spisgan_images(imgs, img_lens):
    """Capture upstream preprocessing for legacy diagnostic scripts."""
    import torch

    class Capture(torch.nn.Module):
        def forward(self, x):
            self.images = x
            return [x]

    model = Capture()
    get_activations([(imgs.clone(), img_lens)], 1, None, model, 3, imgs.device)
    return model.images

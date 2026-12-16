# HiGAN and DKGAN

Whenever cloning or adapting HiGAN, carry the variable-width generator padding fix forward. Check it before training or comparing checkpoints.

- In both train and eval, keep feature padding zero at convolution boundaries, including after affine normalization and local modulation. Exclude invalid columns from training BatchNorm statistics. Set invalid final pixels to -1.
- Test the same short word with identical style, noise and optional local tokens alone and beside a longer word. Compare every valid pixel, including the final character. In training compare the same examples with extra padding, since changing the examples changes BatchNorm statistics.
- Preserve checkpoint keys and the separate FID/KID preprocessing protocol. Run the regression tests after each port.
- In this repo run `python -m unittest discover -s tests -v`. For a fresh upstream clone, port the masking in `networks/BigGAN_layers.py` and `networks/BigGAN_networks.py` together with `tests/test_generator_padding.py` and adapt any differences in the generator API.

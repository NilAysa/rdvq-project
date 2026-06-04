%%writefile README.md
# RDVQ Project

This version continues the RDVQ implementation toward the method described in *Differentiable Vector Quantization for Rate-Distortion Optimization of Generative Image Compression*.

## What changed

- Added a 3-scale encoder/decoder structure using coarse-to-fine latent representations: `z64`, `z32`, and `z16`.
- Updated the vector quantizer to return both hard VQ outputs and the differentiable soft codebook distribution `p_soft`.
- Added a masked Transformer entropy model for autoregressive prediction of VQ indices.
- Added separate rate-loss functions for entropy-only training and joint RD optimization.
- Added a staged training pipeline:
  1. `tokenizer` — trains encoder, VQ codebook, and decoder for reconstruction.
  2. `entropy` — freezes tokenizer and trains the entropy model.
  3. `rd` — performs joint rate-distortion optimization where the rate loss can update the encoder through `p_soft`.

## Main training commands

Tokenizer pretraining:

```bash
python src/train_rdvq.py --stage tokenizer --data_dir data/images --image_size 128 --batch_size 4 --epochs 100 --num_codes 4096 --latent_dim 32 --base_channels 64 --tau 0.1 --lr 1e-4 --output_dir outputs_v6_tokenizer --checkpoint_dir checkpoints_v6 --save_every 10
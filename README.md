# RDVQ Project - Version 5

This is version 5 of the RDVQ research project.

The project is based on the paper:

Differentiable Vector Quantization for Rate-Distortion Optimization of Generative Image Compression

The goal is to gradually build an image compression model using:

- encoder
- vector quantization
- decoder
- entropy model
- rate-distortion loss

## What was added in v5

Version 5 introduces multi-scale latent features.

In previous versions, the encoder produced only one latent feature map.

In v5, the encoder produces three latent feature maps:

z64, z32, z16

These represent different levels of image information:

- z64 contains the most global and coarse information
- z32 contains medium-level information
- z16 contains more detailed information

This makes the model closer to the RDVQ paper, where multi-scale features are used for vector quantization and entropy modeling.

## Main change compared to v4

Version 4 used:

image -> encoder -> one latent map -> VQ -> decoder

Version 5 uses:

image -> encoder -> multi-scale latents -> VQ for each scale -> decoder

The Transformer entropy model now receives VQ indices from all scales.

The indices are processed in coarse-to-fine order:

z64 indices -> z32 indices -> z16 indices

This allows the entropy model to first learn global structure and then predict more detailed tokens.

## Current v5 pipeline

image
-> encoder
-> z64, z32, z16
-> vector quantizer
-> quantized latents and VQ indices
-> Transformer entropy model
-> decoder
-> reconstructed image

## Vector quantization

Each latent scale is passed through the same vector quantizer.

For every scale, the model produces:

- quantized latent features
- hard VQ indices
- soft codebook probabilities
- VQ loss

Hard VQ indices are used by the Transformer entropy model.

Soft codebook probabilities are used for the rate loss.

## Loss function

The total loss is:

total_loss = distortion_loss + vq_loss + lambda_rate * rate_loss

Where:

- distortion_loss measures reconstruction error
- vq_loss trains the vector quantizer
- rate_loss estimates compression cost

## New training metrics

Version 5 also tracks more useful metrics:

- D: distortion loss
- R: rate loss
- bpp: estimated bits per pixel
- PSNR: reconstruction quality
- usage: percentage of used codebook entries
- perplexity: codebook usage stability

These metrics help us see whether the model is learning properly and whether the codebook is being used well.

## How to train

Run:

python src/train_rdvq.py

Outputs are saved in:

outputs_v5_multiscale_transformer/

Checkpoints are saved in:

checkpoints_v5_multiscale_transformer/

## What is still missing

Version 5 is still not a full reproduction of the paper.

Future versions should add:

- better dependency-aware Transformer masking
- staged training
- LPIPS loss
- GAN loss
- real entropy coding
- prefix-based test-time rate control
- stronger evaluation metrics

## Summary

Version 5 is an important step forward because the model now uses multi-scale latent features.

This makes the architecture closer to the RDVQ paper and gives the model a better structure for learning image compression.
# RDVQ Project - Version 4

This is version 4 of the RDVQ research project.

The goal of this project is to gradually implement the main ideas from the paper:

Differentiable Vector Quantization for Rate-Distortion Optimization of Generative Image Compression

## What was added in v4

In version 3, the project used a masked CNN entropy model.

In version 4, the masked CNN entropy model was replaced with a Transformer entropy model.

The Transformer is used to predict VQ indices based on previous indices. This makes the entropy model closer to the idea from the RDVQ paper, where the model learns how many bits are needed to store compressed image tokens.

## Why this was added

The CNN entropy model can mostly learn local relationships.

The Transformer can learn longer relationships between VQ tokens, so it is better for predicting codebook indices.

This prepares the project for future versions with multi-scale latent features and better autoregressive entropy modeling.

## Current v4 pipeline

image -> encoder -> latent features -> vector quantizer -> decoder -> reconstructed image

The vector quantizer produces:

- hard VQ indices
- soft codebook probabilities
- quantized latent features

The hard VQ indices are used by the Transformer entropy model.

The soft codebook probabilities are used for the rate loss.

## Loss

The total loss is:

total_loss = distortion_loss + vq_loss + lambda_rate * rate_loss

Where:

- distortion_loss measures reconstruction error
- vq_loss trains the vector quantizer
- rate_loss estimates compression cost

## How to train

Run:

python src/train_rdvq.py

## What is still missing

This is not the full paper implementation yet.

Future versions should add:

- multi-scale latent features
- better Transformer masking
- staged training
- LPIPS loss
- GAN loss
- better evaluation metrics
- test-time rate control
# RDVQ Project — Version 1

## Overview

This project is an initial research-oriented implementation inspired by the paper:

**“Differentiable Vector Quantization for Rate-Distortion Optimization of Generative Image Compression (RDVQ)”**

The goal of the project is to understand and reproduce the core concepts behind:

- learned image compression,
- vector quantization (VQ),
- latent representations,
- entropy-aware optimization,
- rate–distortion tradeoff,
- differentiable soft relaxation.

This current branch/version represents the **first working prototype**.

It already includes:

- image encoder,
- image decoder,
- vector quantization codebook,
- hard token assignment,
- soft differentiable relaxation,
- entropy-aware loss,
- rate–distortion optimization,
- reconstruction pipeline,
- checkpoint saving,
- output reconstruction visualization.

The implementation is intentionally simplified compared to the full paper in order to understand the mechanics step-by-step.

---

# Current Architecture

The current pipeline is:

```text
Input Image
    ↓
Encoder
    ↓
Latent Features
    ↓
Vector Quantization (VQ)
    ↓
Hard Tokens + Soft Distribution
    ↓
Decoder
    ↓
Reconstructed Image
```

At the same time:

```text
Soft Distribution
    ↓
Entropy Model
    ↓
Rate Loss
```

The total training objective combines:

```text
Distortion Loss
+ VQ Loss
+ λ × Rate Loss
```

---

# Current Project Structure

```text
rdvq-project/
│
├── data/
│   └── images/
│
├── outputs/
│
├── checkpoints/
│
├── src/
│   ├── dataset.py
│   ├── encoder.py
│   ├── decoder.py
│   ├── vq.py
│   ├── entropy_model.py
│   ├── losses.py
│   ├── model.py
│   └── train_rdvq.py
│
├── requirements.txt
└── .gitignore
```

---

# Core Concepts

## 1. Latent Representation

The encoder does not store images directly as pixels.

Instead, it transforms the image into a compressed hidden representation called a:

- latent representation,
- latent feature map,
- latent vectors.

These latent vectors contain compressed semantic information about the image:

- edges,
- textures,
- lighting,
- structures,
- shapes.

Example:

```text
Image → Encoder → Latent Features
```

The model learns which information is important enough to preserve.

---

## 2. Vector Quantization (VQ)

Instead of storing arbitrary latent vectors, the system uses a learned dictionary called a:

```text
Codebook
```

The codebook contains learned visual patterns.

Each codebook entry represents one learned visual concept.

Example:

```text
Entry 15 → sky-like texture
Entry 84 → edge-like structure
Entry 302 → grass-like texture
```

(These are not human labels; the model learns them automatically.)

For each latent vector, the system finds the nearest codebook entry.

This converts continuous latent vectors into discrete tokens.

---

## 3. Tokens

After vector quantization, the image becomes a sequence/grid of discrete indices:

```text
15, 84, 302, 15, 15, 7...
```

These are called:

- tokens,
- codebook indices.

This is similar to how language models use word tokens.

---

## 4. Hard Assignment

Standard VQ uses a hard nearest-neighbor selection.

Example:

```text
Choose ONLY token 15.
```

This creates a one-hot assignment:

```text
Token 15 = 100%
All others = 0%
```

This is called a:

```text
Hard distribution
```

---

## 5. Soft Relaxation

Hard assignment is not differentiable.

To solve this, the implementation also computes a soft probability distribution over all codebook entries.

Example:

```text
Token 15 = 75%
Token 14 = 15%
Token 16 = 10%
```

This is called:

- soft relaxation,
- soft distribution,
- differentiable relaxation.

This allows gradients to flow through the quantization process.

---

## 6. Differentiability

Neural networks learn using gradients.

A function is differentiable if small changes in the input create smooth changes in the output.

Hard nearest-neighbor assignment is not smooth.

Soft distributions are smooth and differentiable.

This is why soft relaxation is necessary.

---

## 7. Gradients and Backpropagation

The model learns using:

```text
Backpropagation
```

The loss is propagated backward through the network.

The gradient tells the model:

```text
How should parameters change to reduce the error?
```

When a component is non-differentiable, gradients cannot properly flow through it.

This is the main challenge of standard VQ systems.

---

## 8. Distortion Loss

Distortion loss measures reconstruction quality.

Current implementation:

```text
MSE Loss
```

This measures pixel-wise difference between:

- original image,
- reconstructed image.

Lower distortion means better reconstruction.

---

## 9. Rate Loss

Rate loss measures compressibility.

The entropy model predicts token probabilities.

If tokens are easy to predict:

```text
lower bitrate
```

If tokens are unpredictable:

```text
higher bitrate
```

The rate loss encourages the encoder to produce:

- structured,
- predictable,
- compressible tokens.

---

## 10. Entropy Model

The entropy model estimates token probabilities.

Current implementation:

```text
Simple global probability model
```

This is intentionally simplified.

The current entropy model does NOT yet use:

- spatial context,
- neighboring tokens,
- autoregressive prediction,
- Transformer attention.

Because of this, the rate term currently remains approximately constant.

---

## 11. Cross Entropy

Cross entropy measures how well the entropy model predicts the soft token distribution.

If prediction is accurate:

```text
Low cross entropy
```

If prediction is poor:

```text
High cross entropy
```

This is used as the current rate loss approximation.

---

# Current Training Behavior

Observed behavior during training:

- total loss decreases,
- distortion loss decreases,
- reconstructions improve,
- VQ loss stabilizes,
- entropy rate remains approximately constant.

This means:

```text
Encoder + Decoder + Codebook are learning correctly.
```

However:

```text
Entropy modeling is still too weak.
```

This is expected for the first prototype.

---

# Current Reconstruction Quality

At early epochs:

- reconstructions appear blurry,
- structures are weak,
- textures are poorly preserved.

At later epochs:

- global scene structure becomes recognizable,
- lighting becomes stable,
- large semantic regions are preserved,
- blur is reduced.

The model learns:

- scene layout,
- horizons,
- object structure,
- color composition,
- large-scale textures.

This demonstrates that latent representations and codebook learning are functioning correctly.

---

# Why Reconstructions Are Blurry

The current implementation only uses:

```text
MSE distortion loss
```

MSE tends to average uncertain details.

This produces:

- blur,
- smoothed textures,
- loss of fine detail.

Modern perceptual compression systems usually add:

- LPIPS,
- GAN losses,
- perceptual feature losses,
- diffusion priors.

These are not yet implemented.

---

# Current Limitations

This implementation does NOT yet include:

- multi-scale latent hierarchy,
- autoregressive Transformer entropy model,
- masked attention,
- LPIPS loss,
- GAN/perceptual training,
- entropy coding bitstream generation,
- adaptive test-time prefix completion,
- advanced perceptual metrics.

The current system is intentionally minimal for educational and research understanding.

---

# Important Current Observation

During training:

```text
Distortion decreases
Rate stays approximately constant
```

This means:

```text
Reconstruction learning works
Entropy-aware compression optimization is still weak
```

This is one of the most important observations in understanding the RDVQ paper.

---

# Next Planned Improvements

## 1. Better Entropy Model

Replace the current global distribution model with:

- CNN entropy model,
- autoregressive entropy prediction,
- masked Transformer.

This should allow:

- lower rate,
- lower bpp,
- meaningful entropy optimization.

---

## 2. Perceptual Losses

Add:

- LPIPS,
- perceptual feature losses,
- potentially GAN losses.

Goal:

```text
Reduce blur
Improve perceptual realism
```

---

## 3. Multi-Scale RDVQ

Implement:

- 16× latent scale,
- 32× latent scale,
- 64× latent scale.

This would better match the original paper.

---

# Running the Project

## Install dependencies

```bash
pip install torch torchvision pillow matplotlib tqdm numpy
```

---

## Start training

```bash
python src/train_rdvq.py
```

---

# Current Output Files

## outputs/

Contains reconstruction comparisons:

```text
Top row    → original images
Bottom row → reconstructed images
```

---

## checkpoints/

Contains saved model weights:

```text
rdvq_epoch_5.pt
rdvq_epoch_10.pt
...
```

---

# Research Significance

Even though this is a simplified implementation, the project already demonstrates:

- learned image compression,
- vector quantization,
- differentiable soft relaxation,
- entropy-aware training,
- latent representation learning,
- rate–distortion optimization.

This forms the foundation for a more advanced RDVQ system.

---

# Current Status Summary

Current version successfully demonstrates:

✅ Encoder/decoder training

✅ Latent representation learning

✅ Vector quantization

✅ Learned codebook

✅ Hard token assignment

✅ Soft differentiable relaxation

✅ Rate–distortion objective

✅ Reconstruction generation

✅ Checkpoint saving

✅ Visual reconstruction progression across epochs

Main remaining challenge:

```text
Improving entropy modeling for meaningful bitrate optimization.
```


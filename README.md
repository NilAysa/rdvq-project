# Update: Masked CNN Entropy Model

This version improves the previous CNN entropy model by adding masked convolutions to make token prediction causal.

## What changed compared to the previous CNN version?

In the previous version, the CNN entropy model used the full token grid as input. That means the model could use information from surrounding tokens without any restriction.

In this version, the entropy model was changed to use a custom `MaskedConv2d` layer. The mask blocks access to future spatial positions, so the model predicts each token using only already available context according to a fixed scan order.

The main change is in:

```text
src/entropy_model.py
where the previous CNN entropy model was replaced with a masked CNN entropy model.

The model still receives hard VQ token indices as input:

indices: [B, H, W]

and still outputs a probability distribution over codebook entries:

q: [B, H, W, K]

where:

B = batch size
H = latent height
W = latent width
K = number of codebook entries

# Why was this change needed?

The previous CNN entropy model was useful because it introduced local context, but it was not realistic for compression.

In real entropy coding, when decoding a token, future tokens are not available yet. Therefore, the model should not use future tokens to predict the current token.

This version makes the entropy model closer to a real autoregressive entropy model by preventing future-token information leakage.

# What does the mask do?

The mask keeps only the valid spatial context.

For a raster scan order from left to right and top to bottom, when predicting a token, the model can use tokens above it and tokens to the left, but not tokens to the right or below.

Example token grid:

A B C
D E F
G H I

When predicting token E, the model can use:

A B C D

but should not use:

F G H I

This is the main idea behind masked autoregressive prediction.

# Mask types

The implementation uses two mask types:

Mask A:
does not allow the layer to see the current token itself

Mask B:
allows the layer to use the current hidden representation,
but still blocks future spatial positions

The first masked convolution uses Mask A, and the following masked convolutions use Mask B.

This is similar to the masking idea used in autoregressive image models such as PixelCNN.

# Why is this closer to the RDVQ paper?

The RDVQ paper uses an autoregressive entropy model to estimate token probabilities for compression.

This implementation is still simpler than the paper’s masked Transformer entropy model, but it follows the same main principle:

predict token probabilities using only valid previous context

So this version is a step closer to the entropy modeling strategy described in the paper.

# Expected behavior

Compared to the previous unrestricted CNN entropy model, this masked version may have a slightly harder prediction task because it cannot use future tokens.

Because of that, the rate loss may not immediately drop as much as before.

However, the result is more realistic for compression because the probability prediction now respects causal decoding constraints.

# Current status

This version now includes:

VQ autoencoder
learned codebook
hard token assignment
soft differentiable relaxation
rate loss
distortion loss
CNN-based entropy modeling
masked causal entropy prediction
Remaining limitations

This is still not the full RDVQ paper implementation.

The current model still does not include:

multi-scale latent hierarchy
masked Transformer entropy model
dependency-aware token ordering across multiple scales
LPIPS loss
GAN loss
real entropy bitstream coding
test-time prefix transmission and completion

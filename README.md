# Update: CNN Entropy Model

This version improves the initial RDVQ prototype by replacing the simple global entropy model with a context-aware CNN entropy model.

## What changed?

In the first version, the entropy model used only a single global probability distribution over all codebook tokens. It did not consider image structure, token position, or neighboring tokens.

This version introduces a **CNN entropy model** that receives the grid of hard tokens and uses local spatial context to predict token probabilities.

In short:

```text
V1:
one global probability distribution for all tokens

CNN version:
token probabilities depend on neighboring tokens

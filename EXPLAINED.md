# What changes when we swap the encoder or change the review rule?

## Why start with ResNet-50?

The professor's experiment asks what the gate contributes. A fixed encoder gives the different gates the same evidence. ResNet-50 exposes a 2048 × 7 × 7 map at 224 pixels and ConvNeXt-Tiny offers a similar 768-channel map. This makes them convenient controls. The best production model is a separate empirical question.

For comparison we also use [DINOv2](https://arxiv.org/abs/2304.07193), a vision transformer pretrained without human class labels. We use a whole-image token for the linear comparison and spatial patch tokens for the gated comparison. A token is a vector describing the whole image or one patch. The two experiments answer different questions. Pooling 16 × 16 patch tokens into 7 × 7 cells discards detail and can change the result.

A custom CNN could reduce latency or fit a particular camera. Training one from scratch on 168 labeled examples per split carries substantial overfitting risk. A text-only LLM needs a vision encoder to see pixels. A vision-language model is worth considering for open-ended identification, text prompts or new species with few annotations. It introduces different pretraining data and a different hypothesis. [Camera-trap recognition with multimodal models](https://arxiv.org/abs/2311.01064) provides context.

## How four qubits enter the pipeline

![Four-qubit circuit](results/extension/circuit.png)

1. The vision model produces a grid of feature vectors. Average and maximum pooling describe which features occur and how strongly they respond.
2. A learned projection compresses the pooled values into four angles between 0 and π. This is a severe information bottleneck. The original feature grid also follows a direct path to the classifier.
3. Each simulated qubit starts in state 0. RY changes the relative amplitudes of its 0 and 1 outcomes. For a single initial RY rotation by angle θ the probability of measuring 1 is sin²(θ/2). At π/2 the two outcomes are equally likely.
4. RZ adjusts relative phase. Later operations can turn phase differences into probability differences. CNOT flips a target bit conditional on its control being 1 on each basis state. It can create correlations between qubits. Two layers use 16 trainable angles and eight CNOTs.
5. Each Z expectation equals P(0) − P(1). For example, 80 zeros and 20 ones give +0.60. A shot samples the four qubits together. A pass produces one complete class probability vector. Six passes at 64 shots would consume 384 joint samples. Exact simulation evaluates the probabilities directly.
6. A channel network converts four values into one adjustment per feature type. A spatial convolution combines those values with local mean and maximum features. The residual multipliers start at zero. The model can therefore learn to use very little of either branch.

In the original circuit the last RZ gates change only phases. The remaining CNOTs rearrange amplitudes without mixing them. The final measurement uses squared magnitudes, so these four parameters cannot change the ideal output. The optional rotated readout inserts a fixed RY(π/4) on each wire before measurement. This restores sensitivity to phase. The Jacobian test checks sensitivity, which by itself says nothing about predictive performance.

There is another limitation. Inside the spatial map, the same four values go to every location. Away from the padded boundary their contribution before tanh is constant across positions. Local image statistics drive the position differences. A stronger future test could condition the circuit on individual patches and compare against an equally local classical model at the same compute cost.

## Why six passes?

The brief proposes six as a reference and asks for 1, 3, 6 and 10. Six has no special statistical status. Extra passes can reduce Monte Carlo variation but cannot repair a systematically wrong prediction. In exact inference the only varying element here is head dropout. In finite-shot evaluation measurement sampling adds another source of variability. Neither should be interpreted as a direct measure of ecological ambiguity.

### The original rule

Take the mean probability for each species across passes. Choose the highest mean. With natural logarithms define H(p) = −Σ p log p and I = H(mean p) − mean H(p). The pilot scores uncertainty as (H + I)/2 and sends the image to review if the score exceeds the 90th percentile of validation scores. The brief supplies the formula. We chose equal weights and the target coverage.

For two species, six identical 51/49 predictions give approximately 0.3465. Six identical 99/1 predictions give 0.0280. Both sets have unanimous votes. Three 99/1 and three 1/99 predictions give about 0.6651 because disagreement is high. An illustrative threshold of 0.25 would accept only the second case. The actual three-class threshold changes across splits.

### The adaptive rule

- Fit a temperature on validation data for each prefix length. The scalar rescales the log of the mean probabilities to minimize validation negative log-likelihood, following the idea of [temperature scaling](https://proceedings.mlr.press/v70/guo17a). This changes confidence while preserving the within-image ranking.
- Express review cost and pass cost relative to the loss of one wrong identification. If review resolves the case perfectly and costs one tenth of a mistake, accepting at the final step is preferable when estimated error is at most 0.10. A 90% calibrated confidence cutoff and 90% target coverage have different meanings.
- Starting at ten passes and working backward, learn an early acceptance threshold at each earlier step. Minimize observed validation mistakes plus the cost of further passes and reviews. No early acceptance below the final confidence requirement is allowed. The policy requests further passes only on pending rows.
- We evaluate review costs of 0.05, 0.10 and 0.20 and a pass cost of 0.001 in mistake units. These are scenarios, not measured field costs. At 0.10 an image with 0.98 calibrated confidence may exit early. A difficult image at 0.74 confidence after ten passes goes to review.
- Offline comparisons replay the same ten dropout draws so policies see identical evidence. Reported passes count requests the policy would make. This is not a timed speedup. A real deployment should measure the cost of feature extraction, review and errors separately.

The fitted temperatures, early cutoffs and checkpoint selection reuse a small validation set. This can overfit. Treat this as an exploratory comparison. Reserve a fresh calibration set and an untouched camera-level test cohort before deployment. Compare against simple maximum confidence and fixed-pass calibrated baselines. The error rate among automatically accepted images is the relevant outcome, alongside workload and missed empty frames. [Selective classification](https://arxiv.org/abs/1705.08500) explains this trade-off.

### A single-pass alternative

In sets.py a separate linear classifier trains for exactly 100 epochs on frozen embeddings. The 36 calibration labels are excluded from fitting and epoch selection. Rank 1 − p(true class) on calibration images. With tolerated miscoverage α, use the ceiling of (n+1)(1−α) as the rank. Keep all species whose score is no larger than that cutoff. Automatically label a singleton set. Request review for empty or multi-species sets.

[Split conformal prediction](https://arxiv.org/abs/2107.07511) concerns marginal inclusion of the true label under exchangeability. It cannot guarantee an error bound conditional on automatic acceptance or protect against unseen species. Class-stratified samples and shared cameras also complicate the assumption. Even observing zero errors in 36 independent decisions would leave a one-sided 95% binomial upper limit near 8%. A small pilot cannot certify 99% reliability.

## What would be a defensible contribution?

Channel and spatial attention already appear in [CBAM](https://arxiv.org/abs/1807.06521), and [QAE-Net](https://arxiv.org/abs/2507.11217) studies quantum channel attention. [Quantum benchmarking work](https://arxiv.org/abs/2403.07059) motivates careful classical comparisons. This focused literature check cannot establish priority.

The strongest question is whether sample-specific circuit values lower accepted errors at a fixed review budget after replacing the backbone and controlling for calibrated classical predictions. A second question is whether circuit sensitivity predicts downstream failure. A third is whether a cheaper adaptive policy retains accuracy when lighting and occlusion change. These are hypotheses to test. The pilot should report failures as clearly as gains. A successful study could be useful even if a simple classical rule wins.

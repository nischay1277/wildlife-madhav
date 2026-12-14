# Does a four-qubit gate reduce review work in wildlife recognition?

## Abstract

A five-split pilot compared whole-image embeddings, spatial feature modulation and review policies on three Snapshot Serengeti categories. DINOv2-Base with a linear classifier had the highest mean accuracy in the whole-image comparison, 97.8%. With a quantum spatial gate, the same encoder reached 95.6%. An adaptive policy cut the mean number of stochastic head evaluations from six to 1.79 but increased accepted errors from four to seven across 180 known-animal test appearances. A secondary iWildCam sample showed no quantum accuracy gain over the classical gate. The results motivate a larger evaluation of calibration and detector failures before field use.

## 1. Introduction

A wildlife monitoring system spends resources both on computation and on expert review. Accepting a wrong label can corrupt a species count. Rejecting every difficult frame can overwhelm reviewers. We ask whether a sample-specific quantum gate makes better decisions at the same review budget than a classical gate, and whether repeated inference earns its cost.

## 2. Related work

[CBAM](https://arxiv.org/abs/1807.06521) studies spatial and channel attention. [QAE-Net](https://arxiv.org/abs/2507.11217) uses quantum circuits for channel attention. [DINOv2](https://arxiv.org/abs/2304.07193) supplies a strong frozen visual representation. [Selective classification](https://arxiv.org/abs/1705.08500) frames the trade-off between error and coverage. These precedents make a claim of novelty from combining components alone premature. Our exploratory contribution is to measure which apparent gains persist after controlling the classifier, the review workload and the image-specific circuit output.

## 3. Method

The [architecture](METHODS.md) uses a pretrained image encoder, four input rotations and two variational layers. Four Z expectations guide residual channel and spatial gates. A separate linear probe uses a single image descriptor with no circuit. The [decision rules](EXPLAINED.md) compare a fixed number of stochastic passes against validation-fitted early acceptance and an independent one-pass prediction-set method.

![Circuit and measurement](results/extension/circuit.png)

## 4. Experimental setup

We selected 240 labeled animal frames and 20 empty triggers from [Snapshot Serengeti](https://doi.org/10.1038/sdata.2015.26). Each split contains 168 training, 36 validation and 36 test examples. One frame per sequence prevents burst duplication. Across seeds, 136 distinct images contribute 180 test appearances. The 20 empties repeat. Time of capture approximates illumination. Human boxes favor large, visible animals. We also evaluated [iWildCam 2022](https://lila.science/datasets/iwildcam-2022/) on 240 separate animal frames, 20 ambiguous detections and 20 empty frames. See [reproduction details](REPRODUCE.md) for sampling, optimization, noise and pairing.

## 5. Findings

### Encoder choice depends on the representation

| Frozen encoder | Whole-image linear probe | Plain spatial head | Classical gate | Quantum gate |
|---|---:|---:|---:|---:|
| ResNet-50 | 96.11% | 96.11% | 95.00% | 96.67% |
| DINOv2-Small | 95.00% | 90.00% | 89.44% | 91.11% |
| DINOv2-Base | **97.78%** | 94.44% | 94.44% | 95.56% |

The linear probe uses a whole-image token for transformers or global mean features for ResNet. The other columns use six stochastic passes over spatially pooled features and a separately trained head. Compare encoders within a column. The extension controls minibatch order across heads, so the ResNet entries differ from the [original pilot](OBSERVATIONS.md). The larger transformer's probe gained three correct predictions over ResNet, with a paired sign-flip p-value of 0.50. The sample is too small to establish a general advantage.

![Spatial comparisons](results/extension/spatial.png)

### Review workload and accepted errors

For the DINOv2-Base quantum head, each row covers the same 180 known-animal appearances. Review cost is set to one tenth of a misclassification, with each head evaluation charged one thousandth. These are illustrative preferences. Empty frames are evaluated separately.

| Rule | Mean passes | Reviews | Wrong labels accepted | Wrong labels at exactly 4 reviews per split |
|---|---:|---:|---:|---:|
| Original six passes | 6 | 28 | 4 | 4 |
| Calibrated one pass | 1 | 30 | 3 | 4 |
| Calibrated six passes | 6 | 18 | 4 | 5 |
| Adaptive | 1.79 | 9 | 7 | 4 |

At equal review capacity, adaptive inference tied the original rule. At its own operating point it saved 19 reviews but admitted three extra errors, and sent only 54 of 100 empty appearances to review versus 82 for the original rule. Calibrated one-pass inference incurred the lowest illustrative cost among these four options. With the adaptive review cost lowered to 0.05, reviews rose to 19 and accepted errors fell to four. This sensitivity is a reason to measure field costs.

![Policy comparisons](results/extension/policies.png)

### One-pass prediction sets and detection failures

With independent calibration labels and nominal 10% miscoverage, the DINOv2-Base linear classifier accepted 161 of 180 animal appearances, including two errors. It also accepted 35 of 100 empty appearances. Calibration on known species cannot by itself screen out unfamiliar inputs.

The alternative detector-first workflow used MegaDetector v5a at 640 px and a 0.60 threshold. It passed 110/120 elephants, 73/80 female lions and 40/40 reedbuck. One of 20 empties passed detection. New folds among the 223 qualifying animals produced 34 held-out frames per split. Of 170 detected test appearances, the single-pass DINOv2-Base prediction-set rule automatically labeled 161, including three mistakes. It referred nine detected animals, all 85 appearances of missed animals and all 100 empty appearances for review. The 85 are the same 17 misses repeated five times. This is a stress accounting exercise. It does not estimate field prevalence. The detection cohort differs from the original cohort, so a direct accuracy comparison would be misleading.

### Does the circuit account for the gain?

On the original five quantum checkpoints, replacing image-specific expectations with their training mean or bypassing the gates produced zero top-label changes across 180 test appearances. Mean Brier score increased from 0.0920 to 0.0970 with the training mean and to 0.1003 with the bypass. The probability changes merit study. This intervention does not isolate the effect of training with a gate. The comparison uses matched dropout on batches of 36, so scores differ slightly from the original 56-frame batches.

The final four phase parameters are invisible to the original measurement. Rotating the measurement basis made their derivatives nonzero, but accuracy on DINOv2-Base was 95.0% with or without entanglers in that variant. The original ring reached 95.6%. The [component study](results/extension/components.csv) provides no consistent evidence that entanglement drives the result.

At the highest simulated noise scale, mean absolute Z drift was 0.488 before correction, 0.472 after readout inversion and 0.094 after linear zero-noise extrapolation. No simulated setting changed the predicted label relative to its matched ideal run. This can reflect weak gate influence. It cannot establish hardware resilience or locate a failure threshold.

### Secondary results and generalization

On Serengeti detector-qualified frames, the six-pass quantum and classical heads scored 96.47% and 95.88%. On iWildCam the plain head scored 90.0% and both gates scored 89.44%. The quantum and classical heads sent 53% and 58% of ambiguous appearances to review. The latter experiment used the archive's v4 detections. These are three-class experiments with different species on each dataset.

### End-to-end fine-tuning

Both seed-41 ResNet-50 runs completed the prescribed 25 epochs. Validation selected epoch 3 for both heads, before unfreezing. Each selected checkpoint scored 33/36 on the test set using six passes. The [epoch losses](results/extension/epochs.csv) show no validation improvement from the unfrozen phase. This is one paired run. It cannot establish whether fine-tuning works on larger cohorts.

## 6. Conclusion

Start with DINOv2-Base whole-image features and a calibrated single-pass baseline. Keep the six-pass rule as a research control. Treat early stopping as a workload option that requires an explicit error tolerance. The strongest finding is the gap between circuit sensitivity and downstream label sensitivity. There is no demonstrated quantum advantage. A confirmation study needs additional species, field review costs, verified IR labels, camera-disjoint evaluation, an independent calibration set for adaptive policies and repeated end-to-end training. These results do not establish full-benchmark performance, identical compute cost, hardware robustness or publication priority.

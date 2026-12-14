# Reproducing the extended study

Use the isolated Python environment described in [README](README.md). Run from the repository root. The new experiments use the original manifest and pilot checkpoints. Retain the pilot cache after following the original training instructions. Start with a fresh cache when changing images or model settings. The scripts reuse files by name.

## Order of operations

```powershell
python review.py
python interventions.py
python backbones.py
python patches.py
python sets.py
python source_frames.py
python detector.py
python detected_sets.py
python archive.py
python iwild_frames.py
python compare.py resnet s b iwild md
python ablate.py
python finetune.py
python -m unittest -v test_pipeline test_decisions
python verify.py
python check_extension.py
python plots.py
```

Run the scripts sequentially on memory-constrained machines. Downloads and checkpoints consume several GB. The comparison uses exact statevector probabilities. Machine-specific timing is excluded from the comparisons. The original scripts remain available. Results in [the extension folder](results/extension/) are distinct from [the original pilot](results/pilot/).

## Inputs

- The two ViT/14 checkpoints are the [official DINOv2 models](https://github.com/facebookresearch/dinov2). The inference adapter reads tensors only, interpolates the positional grid for 224 × 224 inputs and uses the original ImageNet normalization. The spatial experiment pools 16 × 16 patch vectors to 7 × 7. The linear experiment uses the class token. This is an independent PyTorch implementation. No numerical parity claim is made against a reference runtime.
- The [MegaDetector v5a](https://github.com/agentmorris/MegaDetector/releases/tag/v5.0) adapter checks the published checkpoint digest and uses a restricted tensor loader. It runs on letterboxed 640 px frames to reduce CPU cost. Take the top animal detection whose most likely category is animal. Expand the square by 10% per side and keep confidence at least 0.60. Lower-confidence positive frames enter the ambiguous pool as whole frames. Empty annotations remain empty regardless of detections. The starting sample was selected using large human boxes. This understates difficulty relative to an unfiltered event stream. The detector implementation and reduced resolution may differ from standard 1280 px inference.
- [iWildCam 2022](https://lila.science/datasets/iwildcam-2022/) uses the supplied MegaDetector v4 results. Download only selected ZIP members through HTTP range requests. Check [the fixed sample](results/iwildcam/sample.json) to reproduce the 280 unique sequences selected with seed 142. Choose 40 day and 40 night frames per species for impala, plains zebra and African elephant, 20 empty frames and 20 low-confidence positives. Animal scores above 0.05 and below 0.60 define ambiguous positives. Their crops retain the top box. Test them separately from empty frames. Classes use alphabetical order among the three scientific names. This within-training-set study does not use the competition test split.
- Each experiment uses seeds 41–45, one image per sequence, and proportional rounding within species and estimated lighting. The same camera can occur in both training and test. No claim about unseen locations or verified infrared is supported. Detector selection changes fold sizes. Compare models within a cohort.

## Reading the tables

- backbones.csv and probe_b.csv report whole-image linear tests. A normalized embedding feeds a zero-initialized linear classifier with inverse-frequency loss. Select by validation NLL within 200 full-batch AdamW steps. The small-model rerun in probe_s.csv checks the implementation.
- Files beginning with resnet, s and b use the original Serengeti folds with ResNet-50, DINOv2-Small and DINOv2-Base spatial features. Files beginning with md and iwild use ResNet-50 on detector crops. The five groups share the 25-epoch frozen-encoder schedule and identical minibatch order across heads within a split. The initial pilot used a different training random stream. Treat each group as its own comparison. Parameter counts vary with encoder width.
- fixed1, fixed3, fixed6 and fixed10 use the original validation percentile. calibrated variants apply validation temperature scaling and a cost-based decision. adaptive uses the same calibration and validation-fitted early exit. adaptive0.05 and adaptive0.2 vary review cost. See [the explanation](EXPLAINED.md). Mean cost counts only known-species cases. Empty and low-score detections have separate review rates. Fixed capacity ranks each test batch and retains the nearest 90% regardless of the threshold. This retrospective measure cannot be used as an online threshold. AUPR in the pilot is average precision.
- In each decisions file, target −1 means empty and −2 means ambiguous. The score is combined uncertainty for fixed6 and one minus calibrated confidence for adaptive. Pass counts are simulated from the same ten draws and checked with a separate active-row inference test.
- sets.csv uses fixed training and calibration-only validation labels. detected_sets.csv also screens with v5a. A rejected detector frame goes to review. Detection failures among known animals are included on every split for the workload check. The standalone md_scores.csv instead scores confident crops and reports the low-confidence pool separately.
- interventions.csv evaluates original frozen checkpoints with matched dropout and 36-item batches. The pilot used 56 including empty frames, so dropout masks and probability scores can differ. A constant replacement uses the training-set mean output. The untrained_angles condition sets the trainable angles to zero. No intervention retrains the head.
- mitigation.csv uses the original synthetic noise model for all five seeds. Readout inversion assumes a known 2% symmetric flip. Linear zero-noise extrapolation uses twice the corrected expectation at half scale minus the corrected expectation at full scale. No clipping is applied to the extrapolated estimate. Scale zero is a numerical cross-check. No hardware measurements were taken.
- components.csv retrains nine DINOv2-Base variants including the original, linear or absent CNOT rings, RX encoding, single branches, alpha initialized at 0.1, and the extra fixed measurement rotation with and without CNOT. sensitivity.csv records the norm of each angle's derivatives across 32 synthetic inputs for a seeded circuit.
- finetune.csv uses one paired seed on the original sample with 3 frozen and 22 unfrozen epochs, then restores the minimum validation loss over all 25. A selected epoch of three or less means the warm-up checkpoint won. The saved training history is separate.
- paired.csv uses exact two-sided paired sign-flip permutation tests for exploratory differences. Repeated splits overlap. With five pairs a two-sided exact test cannot reach 0.05. No multiplicity adjustment or confirmatory test is claimed.

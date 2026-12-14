# Regional quantum attention on the existing wildlife samples

This experiment uses the same saved five splits from the Serengeti and iWildCam pilot. Each fold uses 168 training images, 36 for model selection and 36 for testing. Each dataset has three known species. The same camera can appear across splits, and there are 180 test appearances per dataset with some repeated images. This comparison focuses on known-species classification. Earlier experiments cover empty-trigger and ambiguous-frame review. The experiment uses the 224-pixel crops already stored by those studies. The source releases and checkpoint digests are recorded in [the weights table](results/patch/weights.csv).

## Models and controls

- DINOv2-Base preserves the project's previous global classifier as a reference. DINOv3-Small and Base use the public timm checkpoints with ImageNet normalization and images at 224 pixels. BioCLIP uses its official ViT-B/16 checkpoint and CLIP normalization. The fusion concatenates individually normalized BioCLIP and DINOv3-Base global and regional descriptors. [DINOv2](https://github.com/facebookresearch/dinov2), [DINOv3-Small](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m), [DINOv3-Base](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m), [BioCLIP](https://huggingface.co/imageomics/bioclip)
- Each encoder uses a frozen whole-image embedding and a linear classifier. A simple pooling control fits the same classifier on the combined global and mean spatial embeddings. The models use up to 200 iterations with validation loss used to select the checkpoint.
- Regional refinement adds a small residual classifier to the original global logits. Spatial tokens are pooled to a 7Ã—7 grid and then to nine local regions. The multi-scale experiment uses 14 regions across whole-frame, quadrant and local scales. Each region gets four features for a shared 16-parameter quantum circuit or a 16-parameter classical mapping. Both versions use identical inputs, residual projection, attention scoring, initialization protocol and training schedule. The two routes have separate fitted thresholds. Parameter counts match within each classical and quantum pair. Actual computational costs depend on the circuit and hardware.
- The four-qubit circuit uses exact statevector simulation and a final basis rotation. A numerical test compares its outputs and both input and parameter gradients with PennyLane. One circuit evaluation is needed per region on an image forwarded to the quantum classifier.
- The router picks a base-classifier confidence cutoff using validation negative log-likelihood. It can decline all refinement. At test time it forwards the low-confidence subset. The test checks that computing the residual only for these images gives the same predictions as replay from precomputed results. The comparison does not model data transfer or hardware latency.
- BioCLIP is also evaluated with a fixed set of three text prompts per species, averaged in embedding space. That zero-shot check uses no target-dataset training or validation labels. The training data of the external encoders were not audited for overlapping images.
- The review-budget comparison ranks each method by its maximum class probability and retains 32 of 36 images per split. This is a retrospective comparison at the same workload. Deployment would require a validation-set threshold and a separate check on out-of-distribution images.

## Results

The strongest observed Serengeti score remained 97.78%. DINOv3-Base reached it with either regional gate, matching the earlier DINOv2-Base global classifier. On iWildCam, the DINOv3-Small global classifier reached 92.22%, four additional correct test appearances over the previous 90.00% plain ResNet-50 result.

| Frozen encoder | Serengeti global | Classical patch | Quantum patch | iWildCam global | Classical patch | Quantum patch |
|---|---:|---:|---:|---:|---:|---:|
| DINOv2-Base | 97.78% | 97.78% | 97.22% | 90.56% | 90.56% | 89.44% |
| DINOv3-Small | 95.00% | 95.00% | 95.00% | 92.22% | 91.67% | 91.67% |
| DINOv3-Base | 96.67% | 97.78% | 97.78% | 90.00% | 90.56% | 90.56% |
| BioCLIP | 90.56% | 91.11% | 91.11% | 87.22% | 88.33% | 88.89% |
| BioCLIP + DINOv3-Base | 95.56% | 96.11% | 96.11% | 90.56% | 90.00% | 90.00% |

![Accuracy by encoder and refinement method](results/patch/accuracy.png)

- **DINOv3-Base multi-scale refinement.** On iWildCam, it raised accuracy from 162/180 to 164/180. The matched classical gate scored 163/180 and simple mean pooling scored 165/180. At a fixed workload of four reviews per split, the routed quantum model, routed classical model and global model each accepted six errors across the five splits.
- **Routing cost.** DINOv3-Base routed multi-scale refinement evaluated 35/180 appearances on iWildCam and 141/180 on Serengeti. In each dataset it preserved the corresponding always-on quantum accuracy. At 14 circuit evaluations per routed image, these are 490 and 1,974 exact circuit evaluations, respectively, compared with 2,520 each when applied to every image. The encoder still runs for every image.
- **BioCLIP and fusion.** Quantum patch attention gained one correct iWildCam appearance over classical attention with BioCLIP features. Routing kept that accuracy while forwarding 84 appearances. Fusion performed below the best individual model on each dataset. The fixed BioCLIP text prompts achieved 56.11% on Serengeti and 82.22% on iWildCam.
- **Interpretation.** One test appearance corresponds to 0.56 percentage points. The quantum-versus-classical differences are zero or on the order of one prediction in the strongest comparisons. The test sets overlap across seeds, and they cover only three species each. The observed routing benefit concerns circuit use. The data do not establish a substantial quantum accuracy advantage or a measured latency gain.

The [aggregate scores](results/patch/summary.csv) and [paired differences](results/patch/paired.csv) are generated from the same saved splits. Per-image probabilities and routing decisions are in [the results directory](results/patch/). The verifier recomputed accuracy, matched every test index to the prior experiment and checked that skipped images retained their global prediction. The circuit test compared values and gradients with PennyLane.

## Reproduce

From the repository root, start with the prepared image cache and saved splits described in [REPRODUCE.md](REPRODUCE.md). Use the original DINOv2-Base files from the extension. Keep pretrained weights and downloaded images in the ignored cache.

```powershell
python -m pip install timm==1.0.32 open_clip_torch==4.3.0
curl.exe --fail --location --retry 5 --retry-all-errors https://huggingface.co/imageomics/bioclip/resolve/main/open_clip_pytorch_model.bin -o cache/bioclip.bin
curl.exe --fail --location --retry 5 --retry-all-errors https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/resolve/main/model.safetensors -o cache/dino3.safetensors
curl.exe --fail --location --retry 5 --retry-all-errors https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/resolve/main/model.safetensors -o cache/dino3b.safetensors
python field_features.py
python new_encoders.py dino3 dino3b bioclip
python test_patch.py
python patch_study.py dino2 dino3 dino3b bioclip fusion
python bioclip_prompts.py
python summarize_patch.py
```

[Summary and paired comparisons](results/patch/) include accuracy, macro-F1, probability scores, route volume, and counts of corrections and regressions relative to the global classifier. Paired significance tests use an exact sign-flip test over five paired splits. The test sets overlap and the comparisons are exploratory.

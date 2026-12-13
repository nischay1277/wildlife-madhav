# Experimental protocol and scope

## Question

At six stochastic passes, does quantum-guided channel and spatial modulation reduce expected calibration error, multiclass Brier score and area under the risk–coverage curve relative to parameter-matched classical modulation with MC dropout? Lower values favor the quantum model. The analysis is exploratory. The sample is small and the five held-out sets overlap.

## Sample and split

[Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) season 1 provides sequence labels and separate human box annotations. See [Swanson et al. (2015)](https://doi.org/10.1038/sdata.2015.26) and the [CDLA permissive license](https://cdla.io/permissive-1-0/). The manifest lists source paths, sequence keys, labels, proxy light and pixel boxes. Images stay in the local cache.

After a seeded shuffle, take one qualifying frame per sequence. Require a single category and, for animals, a box of at least 40,000 square pixels. Choose the largest box. Expand its longer side by 10% at each edge to form a square, pad outside-image areas black, resize to 224 × 224 and normalize with ImageNet statistics. Empty frames retain the entire scene with square padding. Shape and context differences can make empty detection artificially easy. Label noise remains possible because species labels refer to whole sequences. Sampling favors visible animals.

| Category | Day | Night | Train | Validation | Test | OOD |
|---|---:|---:|---:|---:|---:|---:|
| Elephant | 60 | 60 | 84 | 18 | 18 | 0 |
| Female lion | 40 | 40 | 56 | 12 | 12 | 0 |
| Reedbuck | 20 | 20 | 28 | 6 | 6 | 0 |
| Empty | 10 | 10 | 0 | 0 | 0 | 20 |
| Total | 130 | 130 | 168 | 36 | 36 | 20 |

Use camera timestamps from 06:00 up to 18:00 as day. Night is a time proxy and does not verify infrared capture. Head and tail refer to the largest and smallest training classes in this deliberately imbalanced sample. These slices each contain one class and confound frequency with species. Split separately within each category and light combination using seeds 41–45. Cameras can recur between folds. The same empty frames are used for each seed.

## Architecture

```mermaid
flowchart LR
  A["224 × 224 crop"] --> B["ResNet-50 stage 4<br/>2048 × 7 × 7"]
  B --> C["Mean + max pooling<br/>4096 → 128 → 4 angles"]
  C --> D["Four qubits<br/>4 Z expectations"]
  D --> E["Channel MLP<br/>4 → 512 → 2048"]
  D --> F["Spatial 3 × 3 convolution"]
  B --> F
  B --> G["Residual scaling"]
  E --> G
  F --> G
  G --> H["Mean pool · LN · dropout<br/>3 logits"]
  H --> I["Average probabilities<br/>entropy + mutual information"]
```

```mermaid
flowchart LR
 A["|0000⟩"] --> B["RY per input angle"]
 B --> C["RY then RZ per wire"]
 C --> D["CNOT 0→1, 1→2, 2→3, 3→0"]
 D --> E["Second RY and RZ layer"]
 E --> F["Repeat ordered ring"]
 F --> G["Joint probabilities → Z means"]
 G --> H["tanh channel gate"]
 G --> I["tanh spatial gate"]
```

The projection uses layer normalization, GELU, dropout 0.1 and π times sigmoid. PennyLane default.qubit backpropagates through exact probabilities. Finite sampling draws joint computational basis outcomes, preserving inter-qubit correlations. Classical-CSM uses a bias-free 4→2→4 SiLU MLP with tanh output and 16 weights, matching the circuit's 16 angles. The MPS uses open bonds of size two and a local cosine/sine half-angle map. The gated models share the same branches and two zero-initialized residual scales. The plain baseline bypasses both branches. Training uses the same classifier initialization per seed. The ensemble combines three independently initialized classical gates with two dropout draws each.

## Optimization and evaluation

The pilot caches frozen ImageNet ResNet-50 features. Inverse-frequency cross-entropy uses smoothing 0.05. AdamW uses decay 0.0001, gradient norm limit 1 and batches of 24. After three epochs at 0.001, the head and gate rate starts at 0.0005 with 22 cosine-decay epochs. Select minimum validation loss over 25 epochs. The optional full mode unfreezes the encoder at epoch four with rate 0.0001. That mode was not measured.

Only classifier dropout (0.25) stays active during evaluation. Average softmax probabilities before scoring. Use the mean of predictive entropy and mutual information in nats for ranking. Abstain above the validation 90th percentile. Report observed test coverage and retained accuracy separately from fixed-coverage risk. AURC averages cumulative error at each retained count in ascending uncertainty order. Partial AURC averages through the nearest 80% or 90% count. ECE uses ten equal bins. Brier sums squared class errors per image. Empty is the positive class for AUROC and average precision (AUPR). Slice macro-F1 and balanced accuracy average over labels present in the slice.

Stress the test set using horizontal blur widths 5 and 9, gamma exponents 1.5 and 2, white haze blends 20% and 40%, and central green square masks of side 96 and 128 pixels. The masks approximate occlusion. The clean and stress batches differ in size so MC masks can differ. For the separate first-seed noisy slice comparison, masks match within each condition.

Simulate the first seed with PennyLane default.mixed. At unit scale, apply independent single-wire depolarization of 0.001 after rotations and 0.01 per participating wire after CNOT. Thermal relaxation uses T1 50 μs and T2 70 μs at zero excited-state population, with 30 ns rotations and 300 ns CNOTs. Scale both durations and probabilities. Add independent symmetric 2% readout flips at nonzero noise. Correct each Z mean by dividing by 0.96. This assumes exact knowledge of the readout channel. The approximation excludes correlated two-qubit faults, hardware runs and zero-noise extrapolation.

CPU timings depend on concurrent load. Resource measurements use a single normalized image, one encoder execution and six head evaluations, median of five timed repeats after warmup. Exclude file I/O and detection. Profiler FLOPs only cover supported operations. Parameter counts match for classical and quantum gates, while actual computational cost differs. The circuit depth counts parallel rotations and ordered ring operations. A finite budget consumes passes × shots per image. In the CSV files shots=0 means exact expectations.

All intervals reported as spread are sample SD over splits. Paired two-sided Wilcoxon tests exclude zero differences and use exact enumeration on nonzero ranks. With five nonzero pairs the smallest two-sided p-value is 0.0625. Overlapping test samples, ties and many exploratory comparisons limit interpretation.

# Error structure: real human label noise vs. matched random noise (CIFAR-10N)

# This file is also AI-generated, to investigate different noise types as an extension to previous work.

**Setup.**
- One-vs-rest tasks for each CIFAR-10 class. Prevalence is set to 2–50% by subsampling. Training sets have 2,000 or 10,000 images.
- Linear probes are trained on frozen ResNet-50 embeddings, reduced to 256 dimensions with PCA.
- Each probe is trained three ways:
  - `clean`: true labels
  - `human`: real human labels from [CIFAR-10N](https://github.com/UCSC-REAL/cifar-10-100n), in two versions: "aggre" (9% error) and "worse" (40% error)
  - `random_matched`: random flips with *exactly the same* number of false negatives and false positives as the human labels in that sample
- The regularization strength is tuned on held-out data that uses the same (noisy) labels.
- AUC is measured on the clean CIFAR-10 test set. Results cover 10 classes × 3 seeds.

**Result.** Δ = AUC(human) − AUC(random_matched). Positive Δ means real human errors hurt *less*. Brackets are 95% CIs across classes.

| Positives per dimension | 0.16 | 0.39 | 0.78 | 1.6 | 2.0 | 3.9 | 7.8 | 19.5 |
|---|---|---|---|---|---|---|---|---|
| 40% noise | **+0.072** [0.054, 0.091] | +0.032 | +0.032 | +0.006 | +0.010 | −0.001 | −0.002 | −0.002 |
| 9% noise | **+0.030** [0.012, 0.048] | +0.002 | +0.007 | 0.000 | +0.001 | +0.001 | 0.000 | 0.000 |

When positives are scarce, random-flip simulations **overstate** the harm of real human noise, by up to 0.07 AUC. The gap disappears once positives are plentiful, and at 40% noise it turns slightly negative. Full numbers are in `results/summary.csv`; the plot is `results/crossover.png`.

![crossover](results/crossover.png)

## Run it
```
pip install -r requirements.txt
python error_structure_test.py --quick     # ~5 min smoke test (downloads CIFAR-10 + CIFAR-10N labels)
python error_structure_test.py --jobs 8    # full run
python error_structure_test.py --fast      # CPU-only machine: smaller embedding model
```
- It uses a CUDA GPU, or an Apple-silicon Mac's GPU, automatically if one is available. On Google Colab, pick a T4 GPU runtime and prefix the commands with `!`.
- You can run it from any folder. Embeddings are cached in `error_structure/data/` (git-ignored), and results go to `error_structure/results/` (`results_raw.csv`, `summary.csv`, `crossover.png`).
- Options: `--dim` (probe dimension, default 256), `--prevalences`, `--sizes`, `--seeds`.
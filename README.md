# noiseProject

Code for *"A Theoretical and Empirical Approach to Interpreting Model Performance under Noise for Imbalanced Classes"* (Alexandra Green, Duke University, 2026), plus follow-up experiments.

## Contents
| Path | What it is |
|---|---|
| `main.py`, `modules/`, `config.yaml` | Imbalanced Gaussian experiments with label noise (majority→minority flips), feature noise, or both |
| `results/` | Output of the most recent `main.py` run (`experiment_1.csv`, `plots/`) |
| `datasets/breast_cancer.csv` | Breast-cancer data used by an exploratory code path that is currently disabled |
| `error_structure/` | Real human label noise (CIFAR-10N) compared with random noise that has matched error counts. Has its own README |

## Running the noise experiments
```
pip install -r requirements.txt
python main.py
```
- **Settings:** edit `config.yaml`. `noise.target` is `label`, `quantitative` or `combination`; it also holds the class means and std, the imbalance, and the noise levels.
- **Outputs:** `results/experiment_1.csv` and `results/plots/`.
- **Model:** set in `single_run()` in `main.py`. Logistic regression is the default; decision tree, MLP and SVM are commented alternatives.
- **Real datasets:** to use mammography or abalone-19 instead of synthetic data, uncomment the matching block in `run_experiment()`.

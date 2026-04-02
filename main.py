import numpy as np
import pandas as pd
import yaml
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
import time
import matplotlib.pyplot as plt

from modules.dataset import generate_gaussian_feature
from modules.noise import inject_noise
from modules.evaluation import compute_metrics

from ucimlrepo import fetch_ucirepo 
from imblearn.datasets import fetch_datasets

import kagglehub
from kagglehub import KaggleDatasetAdapter


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    noise_cfg = config.get("noise", {})
    if "levels" not in noise_cfg or noise_cfg.get("levels") is None:
        target = noise_cfg.get("target", "label")
        presets = noise_cfg.get("level_presets", {})
        
        if target == "combination":
            label_levels = presets.get("label")
            feature_levels = presets.get("quantitative")
            if label_levels is None or feature_levels is None:
                raise ValueError(
                    f"Combination mode requires both 'label' and 'quantitative' presets. "
                    f"Available presets: {list(presets.keys())}"
                )
            # Full sweep on one axis, anchors on the other
            noise_cfg["label_levels"] = label_levels
            noise_cfg["feature_levels"] = feature_levels
            noise_cfg["label_anchors"] = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
            noise_cfg["feature_anchors"] = [0.0, 0.25, 0.5, 0.75, 1.0, 2.0, 5.0]
            n_pairs = len(label_levels) * len(noise_cfg["feature_anchors"]) + len(feature_levels) * len(noise_cfg["label_anchors"])
            print(f"Using combination presets: full sweep × anchors (~{n_pairs} pairs before dedup)")
        else:
            resolved = presets.get(target)
            if resolved is None:
                raise ValueError(
                    f"No 'levels' specified and no preset found for target '{target}'. "
                    f"Available presets: {list(presets.keys())}"
                )
            noise_cfg["levels"] = resolved
            print(f"Using '{target}' level preset: {resolved}")
    
    return config


def single_run(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    noise_target: str,
    noise_level: float,
    noise_config: dict,
    noise_seed: int,
    label_noise_level: float = None,
    feature_noise_level: float = None
) -> dict:
    affected_labels = noise_config.get("label").get("affected_labels", None)
    flip_ratios = noise_config.get("label").get("flip_ratios", None)
    feature_indices = noise_config.get("feature_indices")
    quantitative_distribution = noise_config.get("quantitative", {}).get("distribution", "gaussian")

    noise_result = inject_noise(
        X=X_train,
        y=y_train,
        noise_target=noise_target,
        noise_level=noise_level,
        label_noise_level=label_noise_level,
        feature_noise_level=feature_noise_level,
        feature_indices=feature_indices,
        affected_labels=affected_labels,
        flip_ratios=flip_ratios,
        quantitative_noise_distribution=quantitative_distribution,
        random_seed=noise_seed
    )
    
    X_train_noisy = noise_result["X_noisy"]
    y_train_noisy = noise_result["y_noisy"]
    noise_info = noise_result["noise_info"]
    
    # model = svm.LinearSVC(random_state=noise_seed)
    # model = svm.SVC(kernel='rbf', random_state=noise_seed)
    # model = DecisionTreeClassifier(random_state=noise_seed, min_impurity_decrease=0.0005)
    # model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=noise_seed)
    model = LogisticRegression(random_state=noise_seed, max_iter=1000)
    model.fit(X_train_noisy, y_train_noisy)
    
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    
    metrics["noise_target"] = noise_target
    metrics["noise_level_goal"] = noise_level
    if label_noise_level is not None:
        metrics["label_noise_level_goal"] = label_noise_level
    if feature_noise_level is not None:
        metrics["feature_noise_level_goal"] = feature_noise_level
    
    if noise_target == "label" or noise_target == "combination":
        metrics["true_flip_rate_overall"] = noise_info.get("true_flip_rate_overall", 0.0)
        metrics["n_affected"] = noise_info.get("n_flipped", 0)
        for cls_label, rate in noise_info.get("true_flip_rate_per_class", {}).items():
            metrics[f"true_flip_rate_class_{cls_label}"] = rate
        for cls_label, count in noise_info.get("flip_counts_per_class", {}).items():
            metrics[f"flip_count_class_{cls_label}"] = count
    if noise_target == "quantitative" or noise_target == "combination":
        metrics["n_affected"] = "N/A"
        # ACTUAL realized noise scale per feature (comparable to noise level goal)
        for feat_idx, actual_scale in noise_info.get("actual_scale_per_feature", {}).items():
            metrics[f"actual_noise_scale_feature_{feat_idx}"] = actual_scale
        for feat_idx, feat_std in noise_info.get("feature_stds", {}).items():
            metrics[f"empirical_std_feature_{feat_idx}"] = feat_std
        for feat_idx, noise_std in noise_info.get("actual_noise_stds", {}).items():
            metrics[f"actual_noise_std_feature_{feat_idx}"] = noise_std
        mag = noise_info.get("magnitude_stats", {})
        metrics["noise_mean_abs"] = mag.get("mean_abs", 0.0)
        metrics["noise_mean"] = mag.get("mean", 0.0)
        metrics["noise_std"] = mag.get("std", 0.0)
    
    return metrics, model


def save_decision_tree_viz(model, noise_level, run_idx, output_dir="./results/tree_viz"):
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        model,
        filled=True,
        rounded=True,
        ax=ax,
        fontsize=8,
        max_depth=5  # cap display depth for readability
    )
    ax.set_title(f"Decision Tree — Noise Level: {noise_level:.0%}, Run: {run_idx + 1}\n"
                 f"(Tree Depth: {model.get_depth()}, Leaves: {model.get_n_leaves()})")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"tree_noise{noise_level:.2f}_run{run_idx}.png"), dpi=150)
    plt.close(fig)
    
    tree_text = export_text(model, max_depth=10)
    with open(os.path.join(output_dir, f"tree_noise{noise_level:.2f}_run{run_idx}.txt"), "w") as f:
        f.write(f"Noise Level: {noise_level:.2%} | Run: {run_idx + 1}\n")
        f.write(f"Depth: {model.get_depth()} | Leaves: {model.get_n_leaves()}\n")
        f.write("=" * 60 + "\n")
        f.write(tree_text)

'''
Currently fine for synthetic data; needs to be adjusted for real datasets where labels differ.
'''
def _find_metric_pairs(results_df):
    """Identify per-class precision/recall columns dynamically."""
    metric_pairs = []
    for col in results_df.columns:
        for metric_type in ("precision", "recall", "f1"):
            prefix = f"{metric_type}_class_"
            if col.startswith(prefix) and col[len(prefix):].isdigit():
                cls = int(col[len(prefix):])
                metric_pairs.append((metric_type, cls, col))
                continue
            prefix_short = f"{metric_type}_"
            if col.startswith(prefix_short) and col[len(prefix_short):].isdigit():
                cls = int(col[len(prefix_short):])
                metric_pairs.append((metric_type, cls, col))
    metric_pairs.sort(key=lambda x: (x[0], x[1]))
    return metric_pairs


def plot_combination_metrics(results_df: pd.DataFrame, config: dict, output_dir: str = "./results/plots"):
    """
    For combination noise: plot metrics vs each noise axis, with series for anchor
    levels of the other axis.
    - Label noise plots: x = true_flip_rate_class_0, one series per feature anchor
    - Feature noise plots: x = feature_noise_level_goal, one series per label anchor
    """
    os.makedirs(output_dir, exist_ok=True)
    
    feature_anchors = config["noise"]["feature_anchors"]
    label_anchors = config["noise"]["label_anchors"]
    
    maj_pct = config["dataset"].get("maj_percentage", 0.5)
    class_labels = {0: f"Majority (class 0, {maj_pct:.0%})", 
                    1: f"Minority (class 1, {1-maj_pct:.0%})"}
    
    metric_pairs = _find_metric_pairs(results_df)
    if not metric_pairs:
        print("Warning: No per-class precision/recall columns found. Skipping plots.")
        return
    
    n_fa = len(feature_anchors)
    n_la = len(label_anchors)
    fa_colors = plt.cm.tab10(np.linspace(0.15, 0.85, n_fa))
    la_colors = plt.cm.tab10(np.linspace(0.15, 0.85, n_la))
    
    # --- Label noise axis: x = true flip rate, series per feature anchor ---
    for metric_type, cls, col in metric_pairs:
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, fa in enumerate(feature_anchors):
            subset = results_df[np.isclose(results_df["feature_noise_level_goal"], fa)]
            ax.scatter(subset["true_flip_rate_class_0"], subset[col],
                       alpha=0.3, s=10, edgecolors="none", color=fa_colors[i],
                       label=f"Feature noise = {fa}σ")
        ax.set_xlabel("True Majority Label Flip Rate")
        ax.set_ylabel(metric_type.capitalize())
        ax.set_title(f"{class_labels.get(cls, f'Class {cls}')} {metric_type.capitalize()} vs. Label Noise")
        ax.set_ylim(-0.05, 1.05)
        ax.legend()
        ax.grid(True, alpha=1.0)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{metric_type}_label_class{cls}.png"), dpi=150)
        plt.close(fig)
    
    # --- Feature noise axis: x = feature noise level, series per label anchor ---
    for metric_type, cls, col in metric_pairs:
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, la in enumerate(label_anchors):
            subset = results_df[np.isclose(results_df["label_noise_level_goal"], la)]
            ax.scatter(subset["feature_noise_level_goal"], subset[col],
                       alpha=0.3, s=10, edgecolors="none", color=la_colors[i],
                       label=f"Label flip = {la:.0%}")
        ax.set_xlabel("Feature Noise Level (scale in σ)")
        ax.set_ylabel(metric_type.capitalize())
        ax.set_title(f"{class_labels.get(cls, f'Class {cls}')} {metric_type.capitalize()} vs. Feature Noise")
        ax.set_ylim(-0.05, 1.05)
        ax.legend()
        ax.grid(True, alpha=1.0)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{metric_type}_feature_class{cls}.png"), dpi=150)
        plt.close(fig)
    
    print(f"Combination plots saved to {output_dir}/")


def plot_metrics_vs_noise(results_df: pd.DataFrame, config: dict, output_dir: str = "./results/plots"):
    """
    Generate mean ± std plots of majority/minority precision/recall vs. noise level.
    For label noise: x-axis is true majority flip rate (true_flip_rate_class_0).
    For feature noise: x-axis is noise_level_goal (requested scale in stdevs).
    """
    os.makedirs(output_dir, exist_ok=True)
    noise_target = config["noise"]["target"]
    
    # Determine x-axis column and label
    if noise_target == "label" and "true_flip_rate_class_0" in results_df.columns:
        x_col = "true_flip_rate_class_0"
        x_label = "True Majority Label Flip Rate"
    elif noise_target == "quantitative" and "noise_level_goal" in results_df.columns:
        x_col = "noise_level_goal"
        x_label = "Noise Level (scale in σ)"
    elif noise_target == "combination":
        plot_combination_metrics(results_df, config, output_dir)
        return
    else:
        print(f"Warning: Cannot determine x-axis for target '{noise_target}'. Skipping plots.")
        return
    
    metric_pairs = _find_metric_pairs(results_df)
    if not metric_pairs:
        print("Warning: No per-class precision/recall columns found. Skipping plots.")
        print(f"  Available columns: {list(results_df.columns)}")
        return
    
    # Determine majority/minority labels from class distribution
    maj_pct = config["dataset"].get("maj_percentage", 0.5)
    class_labels = {0: f"Majority (class 0, {maj_pct:.0%})", 
                    1: f"Minority (class 1, {1-maj_pct:.0%})"}
    
    for metric_type, cls, col in metric_pairs:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(results_df[x_col], results_df[col], 
                   alpha=0.3, s=10, edgecolors="none")
        ax.set_xlabel(x_label)
        ax.set_ylabel(f"{metric_type.capitalize()}")
        ax.set_title(f"{class_labels.get(cls, f'Class {cls}')} {metric_type.capitalize()} vs. {x_label}")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=1.0)
        fig.tight_layout()
        fname = f"{metric_type}_{noise_target}_class{cls}.png"
        fig.savefig(os.path.join(output_dir, fname), dpi=150)
        plt.close(fig)
    
    for metric_type in ("precision", "recall", "f1"):
        cols_for_type = [(cls, col) for mt, cls, col in metric_pairs if mt == metric_type]
        if len(cols_for_type) < 2:
            continue
        
        fig, ax = plt.subplots(figsize=(8, 5))
        for cls, col in cols_for_type:
            label = class_labels.get(cls, f"Class {cls}")
            ax.scatter(results_df[x_col], results_df[col],
                       alpha=0.3, s=10, edgecolors="none", label=label)
        ax.set_xlabel(x_label)
        ax.set_ylabel(metric_type.capitalize())
        ax.set_title(f"{metric_type.capitalize()} (Both Classes) vs. {x_label}")
        ax.set_ylim(-0.05, 1.05)
        ax.legend()
        ax.grid(True, alpha=1.0)
        fig.tight_layout()
        fname = f"{metric_type}_{noise_target}_combined.png"
        fig.savefig(os.path.join(output_dir, fname), dpi=150)
        plt.close(fig)
    
    print(f"Plots saved to {output_dir}/")


def run_experiment(config: dict) -> pd.DataFrame:
    '''data_path = "datasets/breast_cancer.csv"
    df = pd.read_csv(data_path)
    df = df.dropna(axis = 1)''
    X, y = df.drop(columns=["diagnosis"]).values, df["diagnosis"].values
    model = RandomForestClassifier(random_state=1000120)
    model.fit(X, y)
    importances = model.feature_importances_
    feature_names = df.columns.drop("diagnosis")
    forest_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    print(forest_importances)
    while True:
        pass'''

    '''df = df[["diagnosis", "concave points_worst"]]
    X, y = df.drop(columns=["diagnosis"]).values, df["diagnosis"].values
    y[y == 'M'] = 1
    y[y == 'B'] = 0
    y = y.astype(int)'''

    n_samples = config["dataset"]["n_samples"]
    class_0_mean = config["dataset"]["class_0_mean"]
    class_1_mean = config["dataset"]["class_1_mean"]
    class_std = config["dataset"]["class_std"]
    maj_percentage = config["dataset"]["maj_percentage"]
    
    test_size = config["split"]["test_size"]
    
    noise_target = config["noise"]["target"]
    noise_config = config["noise"]
    
    # For combination: separate level lists; for single-target: one list
    if noise_target == "combination":
        label_levels = noise_config["label_levels"]
        feature_levels = noise_config["feature_levels"]
    else:
        noise_levels = noise_config["levels"]
    
    n_runs = config["experiment"]["n_runs"]
    base_seed = config["experiment"]["random_seed_base"]
    data_seed = base_seed

    results = []

    X, y = generate_gaussian_feature(
            n_samples=n_samples,
            class_0_mean=class_0_mean,
            class_1_mean=class_1_mean,
            class_std=class_std,
            maj_percentage=maj_percentage,
            random_seed=data_seed
        )

    # fetch dataset 
    '''banknote_authentication = fetch_ucirepo(id=159) 
    
    # data (as pandas dataframes) 
    X = banknote_authentication.data.features.values
    y = banknote_authentication.data.targets.values.ravel()
    y[y == 'g'] = 0
    y[y == 'h'] = 1
    y = y.astype(int)'''
    
    # # Mammography (IR 42:1, ~97.7/2.3%, 11183 samples, 6 numerical features)
    '''imb_data = fetch_datasets()['mammography']
    X, y = imb_data.data, imb_data.target
    y[y == -1] = 0  # minority (cancer) stays 1'''
    
    # # abalone19 (IR 129:1, ~99.2/0.8%, 4174 samples, 8 features)
    '''imb_data = fetch_datasets()['abalone_19']
    X, y = imb_data.data, imb_data.target
    y[y == -1] = 0  # minority stays 1
    y = y.astype(int)'''
    
    # Same train/test split for all noise levels
    X_train_orig, X_test, y_train_orig, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=data_seed,
            stratify=y  # Maintain class balance in split
        )
    
    max_trees_per_level = config["experiment"].get("tree_viz_per_level", 2)
    trees_saved = {}
    
    # Build iteration list: anchor-based cross for combination, flat list otherwise
    if noise_target == "combination":
        label_levels = noise_config["label_levels"]
        feature_levels = noise_config["feature_levels"]
        label_anchors = noise_config["label_anchors"]
        feature_anchors = noise_config["feature_anchors"]
        # Full label sweep × 3 feature anchors, plus full feature sweep × 3 label anchors
        pairs = set()
        for fa in feature_anchors:
            for ll in label_levels:
                pairs.add((ll, fa))
        for la in label_anchors:
            for fl in feature_levels:
                pairs.add((la, fl))
        noise_iter = sorted(pairs)
        print(f"Combination: {len(noise_iter)} unique (label, feature) pairs × {n_runs} runs = {len(noise_iter) * n_runs} experiments")
    else:
        noise_iter = [(nl, None) for nl in noise_levels]  # (noise_level, None)
    
    for run_idx in range(n_runs):
        data_seed = base_seed + run_idx

        X_train = X_train_orig.copy()
        y_train = y_train_orig.copy()
        
        for level_a, level_b in noise_iter:
            if noise_target == "combination":
                label_nl, feature_nl = level_a, level_b
                noise_level = 0.0  # placeholder; individual levels are what matter
                noise_seed = base_seed + run_idx * 100000 + int(label_nl * 1000) + int(feature_nl * 100)
                print(f"running combination: label={label_nl}, feature={feature_nl}, run {run_idx}")
            else:
                label_nl, feature_nl = None, None
                noise_level = level_a
                noise_seed = base_seed + run_idx * 1000 + int(noise_level * 100)
                print(f"running experiment with {noise_level} noise at run index {run_idx}")

            metrics, model = single_run(
                X_train, y_train,
                X_test, y_test,
                noise_target=noise_target,
                noise_level=noise_level,
                noise_config=noise_config,
                noise_seed=noise_seed,
                label_noise_level=label_nl,
                feature_noise_level=feature_nl
            )
            
            # Save decision tree visualizations for a subset of runs
            if (model is not None 
                and isinstance(model, DecisionTreeClassifier) 
                and trees_saved.get(noise_level, 0) < max_trees_per_level):
                save_decision_tree_viz(model, noise_level, run_idx)
                trees_saved[noise_level] = trees_saved.get(noise_level, 0) + 1
            
            # Add run metadata
            metrics["run"] = run_idx + 1
            metrics["data_seed"] = data_seed
            metrics["noise_seed"] = noise_seed
            
            results.append(metrics)
                
    return pd.DataFrame(results)


def main():
    config = load_config()
    
    noise_target = config["noise"]["target"]
    n_runs = config["experiment"]["n_runs"]
    
    results_df = run_experiment(config)

    # Only add flip_ratios column when running label noise experiments
    if noise_target in ("label", "combination"):
        flip_ratios = config["noise"]["label"].get("flip_ratios", {})
        results_df["flip_ratios"] = str(flip_ratios)
    
    output_path = f"./results/experiment_1.csv"
    results_df.to_csv(output_path, index=False)
    
    plot_metrics_vs_noise(results_df, config)
    
    agg_dict = {
        "accuracy": ["mean", "std"],
        "f1_macro": ["mean", "std"],
    }
    if (noise_target == "label" or noise_target == "combination") and "true_flip_rate_overall" in results_df.columns:
        agg_dict["true_flip_rate_overall"] = ["mean", "std"]
    if (noise_target == "quantitative" or noise_target == "combination") and "actual_noise_scale_feature_0" in results_df.columns:
        agg_dict["actual_noise_scale_feature_0"] = ["mean", "std"]
    
    if noise_target == "combination":
        groupby_cols = ["label_noise_level_goal", "feature_noise_level_goal"]
    else:
        groupby_cols = "noise_level_goal"
    summary = results_df.groupby(groupby_cols).agg(agg_dict).round(4)
    
    return results_df


if __name__ == "__main__":
    results = main()
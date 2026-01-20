import numpy as np
import pandas as pd
import yaml
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from modules.dataset import generate_gaussian_feature
from modules.noise import inject_noise
from modules.evaluation import compute_metrics


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def single_run(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    noise_target: str,
    noise_level: float,
    noise_config: dict,
    noise_seed: int
) -> dict:

    feature_indices = noise_config.get("feature_indices")
    quantitative_distribution = noise_config.get("quantitative", {}).get("distribution", "gaussian")
    category_maps = noise_config.get("qualitative", {}).get("category_maps")
    
    noise_result = inject_noise(
        X=X_train,
        y=y_train,
        noise_target=noise_target,
        noise_level=noise_level,
        feature_indices=feature_indices,
        category_maps=category_maps,
        quantitative_noise_distribution=quantitative_distribution,
        random_seed=noise_seed
    )
    
    X_train_noisy = noise_result["X_noisy"]
    y_train_noisy = noise_result["y_noisy"]
    noise_info = noise_result["noise_info"]
    
    # MODEL ON NOISY DATA
    # important line for adjustments to other models to test
    model = LogisticRegression(random_state=noise_seed, max_iter=1000)
    model.fit(X_train_noisy, y_train_noisy)
    
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    
    # Add noise metadata
    metrics["noise_target"] = noise_target
    metrics["noise_level_goal"] = noise_level
    
    # Add target-specific info
    if noise_target == "label":
        metrics["noise_level_actual"] = noise_info.get("actual_flip_rate", noise_level)
        metrics["n_affected"] = noise_info.get("n_flipped", 0)
    elif noise_target == "quantitative":
        metrics["noise_level_actual"] = noise_info.get("magnitude_stats", {}).get("std", noise_level)
        metrics["n_affected"] = "N/A"
    elif noise_target == "qualitative":
        metrics["noise_level_actual"] = noise_info.get("actual_flip_rate", noise_level)
        metrics["n_affected"] = "N/A"
    
    return metrics


def run_experiment(config: dict) -> pd.DataFrame:
    n_samples = config["dataset"]["n_samples"]
    class_0_mean = config["dataset"]["class_0_mean"]
    class_1_mean = config["dataset"]["class_1_mean"]
    class_std = config["dataset"]["class_std"]
    
    test_size = config["split"]["test_size"]
    
    noise_target = config["noise"]["target"]
    noise_levels = config["noise"]["levels"]
    noise_config = config["noise"]
    
    n_runs = config["experiment"]["n_runs"]
    base_seed = config["experiment"]["random_seed_base"]
    data_seed = base_seed

    results = []

    # constructing the dataset
    X, y = generate_gaussian_feature(
            n_samples=n_samples,
            class_0_mean=class_0_mean,
            class_1_mean=class_1_mean,
            class_std=class_std,
            random_seed=data_seed
        )
    
    for run_idx in range(n_runs):
        data_seed = base_seed + run_idx
        X_copy, y_copy = X.copy(), y.copy()
        
        # Same train/test split for all noise levels within this run
        X_train, X_test, y_train, y_test = train_test_split(
            X_copy, y_copy, 
            test_size=test_size, 
            random_state=data_seed,
            stratify=y  # Maintain class balance in split
        )
        
        for noise_level in noise_levels:
            # TODO: investigate the validity of this
            noise_seed = base_seed + run_idx * 1000 + int(noise_level * 100)
            
            # Run single experiment
            metrics = single_run(
                X_train, y_train,
                X_test, y_test,
                noise_target=noise_target,
                noise_level=noise_level,
                noise_config=noise_config,
                noise_seed=noise_seed
            )
            
            # Add run metadata
            metrics["run"] = run_idx + 1
            metrics["data_seed"] = data_seed
            metrics["noise_seed"] = noise_seed
            
            results.append(metrics)
                
    return pd.DataFrame(results)


def main():
    config = load_config()
    
    noise_target = config["noise"]["target"]
    noise_levels = config["noise"]["levels"]
    n_runs = config["experiment"]["n_runs"]
    
    # Run experiments
    results_df = run_experiment(config)
    
    # Ensure output directory exists
    output_path = f"./results/experiment_1.csv"
    
    results_df.to_csv(output_path, index=False)
    
    summary = results_df.groupby("noise_level_goal").agg({
        "accuracy": ["mean", "std"],
        "f1_macro": ["mean", "std"],
        "noise_level_actual": ["mean", "std"]
    }).round(4) 
    # temporary rounding
    
    return results_df


if __name__ == "__main__":
    results = main()
import numpy as np
from typing import Tuple, List, Union


def inject_label_noise(
    y: np.ndarray,
    flip_probability: float,
    random_seed: int = None
) -> Tuple[np.ndarray, np.ndarray]:

    if not 0 <= flip_probability <= 1:
        raise ValueError(f"flip_probability must be in [0, 1], got {flip_probability}")
    
    if random_seed is not None:
        np.random.seed(random_seed)
    
    n_samples = len(y)
    
    # Generate Bernoulli mask for flipping
    flip_mask = np.random.random(n_samples) < flip_probability
    
    # Flip labels where mask is True (0 -> 1, 1 -> 0)
    y_noisy = y.copy()
    y_noisy[flip_mask] = 1 - y_noisy[flip_mask]
    
    return y_noisy, flip_mask


def inject_quantitative_noise(
    X: np.ndarray,
    noise_scale: float,
    feature_indices: List[int] = None,
    noise_distribution: str = "gaussian",
    random_seed: int = None
) -> Tuple[np.ndarray, np.ndarray]:

    if noise_scale < 0:
        raise ValueError(f"noise_scale must be non-negative, got {noise_scale}")
    
    if noise_distribution not in ["gaussian", "uniform"]:
        raise ValueError(f"noise_distribution must be 'gaussian' or 'uniform', got {noise_distribution}")
    
    if random_seed is not None:
        np.random.seed(random_seed)
    
    X_noisy = X.copy().astype(float)
    n_samples, n_features = X.shape
    
    # Default to all features if not specified
    if feature_indices is None:
        feature_indices = list(range(n_features))
    
    noise_matrix = np.zeros_like(X_noisy)
    
    for idx in feature_indices:
        if idx < 0 or idx >= n_features:
            raise ValueError(f"feature_index {idx} out of bounds for {n_features} features")
        
        ft_noise = np.std(X[:, idx]) * noise_scale # scaling ACCORDING to the noised feature's distribution
        if noise_distribution == "gaussian":
            noise = np.random.normal(loc=0, scale=ft_noise, size=n_samples)
        else:  # uniform
            noise = np.random.uniform(low=-ft_noise, high=ft_noise, size=n_samples)
        
        noise_matrix[:, idx] = noise
        X_noisy[:, idx] += noise
    
    return X_noisy, noise_matrix


def inject_qualitative_noise(
    X: np.ndarray,
    flip_probability: float,
    feature_indices: List[int] = None,
    category_maps: dict = None,
    random_seed: int = None
) -> Tuple[np.ndarray, np.ndarray]:

    if not 0 <= flip_probability <= 1:
        raise ValueError(f"flip_probability must be in [0, 1], got {flip_probability}")
    
    if random_seed is not None:
        np.random.seed(random_seed)
    
    X_noisy = X.copy()
    n_samples, n_features = X.shape
    
    # Default to all features if not specified
    if feature_indices is None:
        feature_indices = list(range(n_features))
    
    # Track which values were flipped
    flip_mask = np.zeros_like(X, dtype=bool)
    
    for idx in feature_indices:
        if idx < 0 or idx >= n_features:
            raise ValueError(f"feature_index {idx} out of bounds for {n_features} features")
        
        # Get possible categories for this feature
        if category_maps is not None and idx in category_maps:
            categories = np.array(category_maps[idx])
        else:
            categories = np.unique(X[:, idx]) # just get all unique elements instead
        
        n_categories = len(categories)
        
        if n_categories < 2:
            continue
        
        # Determine which samples to flip
        to_flip = np.random.random(n_samples) < flip_probability
        flip_mask[:, idx] = to_flip
        
        # For each sample to flip, change to a different category
        for i in np.where(to_flip)[0]:
            current_val = X_noisy[i, idx]
            # Get categories excluding current value
            other_categories = categories[categories != current_val]
            if len(other_categories) > 0:
                X_noisy[i, idx] = np.random.choice(other_categories)
    
    return X_noisy, flip_mask


def compute_actual_flip_rate(original: np.ndarray, noisy: np.ndarray) -> float:
    return np.mean(original != noisy)


def compute_noise_diff(original: np.ndarray, noisy: np.ndarray) -> dict:
    diff = noisy - original
    return {
        "mean": float(np.mean(diff)),
        "std": float(np.std(diff)),
        "min": float(np.min(diff)),
        "max": float(np.max(diff)),
        "mean_abs": float(np.mean(np.abs(diff)))
    }


# TODO: review this one last time
def inject_noise(
    X: np.ndarray = None,
    y: np.ndarray = None,
    noise_target: str = "label",
    noise_level: float = 0.0,
    feature_indices: List[int] = None,
    category_maps: dict = None,
    quantitative_noise_distribution: str = "gaussian",
    random_seed: int = None
) -> dict:
    """
    X, y: used for noise target
    noise_target: "label", "quantitative", "qualitative".
    noise_level: float
        - For "label" or "qualitative": flip probability [0, 1]
        - For "quantitative": noise scale (std for gaussian, half-width for uniform)
    feature_indices: list of int, optional; which features to apply noise to (for feature noise)
    category_maps: category mappings for qualitative noise, to determine what flips to what.
    quantitative_noise_distribution: distribution for quantitative noise, so "gaussian" or "uniform".
    random_seed: seed for reproducibility.
    """
    result = {
        "X_noisy": X.copy() if X is not None else None,
        "y_noisy": y.copy() if y is not None else None,
        "noise_info": {}
    }
    
    if noise_target == "label":
        if y is None:
            raise ValueError("y is required for label noise")
        y_noisy, flip_mask = inject_label_noise(y, noise_level, random_seed)
        result["y_noisy"] = y_noisy
        result["noise_info"] = {
            "target": "label",
            "target_level": noise_level,
            "actual_flip_rate": compute_actual_flip_rate(y, y_noisy),
            "n_flipped": int(np.sum(flip_mask))
        }
    
    elif noise_target == "quantitative":
        if X is None:
            raise ValueError("X is required for quantitative noise")
        X_noisy, noise_matrix = inject_quantitative_noise(
            X, noise_level, feature_indices, 
            quantitative_noise_distribution, random_seed
        )
        result["X_noisy"] = X_noisy
        result["noise_info"] = {
            "target": "quantitative",
            "distribution": quantitative_noise_distribution,
            "scale": noise_level,
            "feature_indices": feature_indices if feature_indices else "all",
            "magnitude_stats": compute_noise_diff(X, X_noisy)
        }
    
    elif noise_target == "qualitative":
        if X is None:
            raise ValueError("X is required for qualitative noise")
        X_noisy, flip_mask = inject_qualitative_noise(
            X, noise_level, feature_indices, category_maps, random_seed
        )
        result["X_noisy"] = X_noisy
        result["noise_info"] = {
            "target": "qualitative",
            "target_level": noise_level,
            "actual_flip_rate": compute_actual_flip_rate(X, X_noisy),
            "feature_indices": feature_indices if feature_indices else "all"
        }
    
    else:
        raise ValueError(f"noise_target must be 'label', 'quantitative', or 'qualitative', got {noise_target}")
    
    return result
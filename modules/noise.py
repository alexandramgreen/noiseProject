import numpy as np
from typing import Tuple, List, Union


def inject_label_noise(
    y: np.ndarray,
    flip_probability: float,
    affected_labels: list,
    flip_ratios: dict = None,
    random_seed: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact-count, ratio-respecting label noise injection.
    
    flip_probability: overall fraction of *eligible* labels to flip [0, 1].
    affected_labels: which class labels are eligible for flipping.
    flip_ratios: dict mapping {class_label: proportion_of_flips}, e.g. {0: 1.0, 1: 0.0}.
        Proportions must sum to 1. Dictates what fraction of the total flipped labels
        come from each class. If None, flips are distributed proportionally to class size.
    random_seed: seed for reproducibility.
    
    Guarantees:
        1. EXACT FLIP COUNT per class: each class gets exactly
           round(ratio * round(flip_probability * n_eligible)) flips,
           capped at (class_size - 1) for non-degeneracy.
        2. STRICT RATIO: a class with ratio 0.0 gets ZERO flips, always.
           If a class hits its cap, the shortfall is NOT redistributed to
           other classes — total flips may be less than requested. The ratio
           is the hard constraint.
        3. NON-DEGENERACY: every class retains at least 1 sample after flipping.
    """
    if not 0 <= flip_probability <= 1:
        raise ValueError(f"flip_probability must be in [0, 1], got {flip_probability}")

    if not affected_labels:
        affected_labels = np.unique(y).tolist()
    
    if random_seed is not None:
        np.random.seed(random_seed)
    
    n_samples = len(y)
    y_noisy = y.copy()
    flip_mask = np.zeros(n_samples, dtype=bool)
    
    # Precompute class indices for all affected labels
    class_indices = {}
    for label in affected_labels:
        class_indices[label] = np.where(y == label)[0]
    
    n_eligible = sum(len(idx) for idx in class_indices.values())
    n_total_flips = int(round(flip_probability * n_eligible))
    
    if n_total_flips == 0:
        return y_noisy, flip_mask
    
    # Default: distribute flips proportionally to class size
    if flip_ratios is None:
        flip_ratios = {
            label: len(class_indices[label]) / n_eligible 
            for label in affected_labels
        }
    else:
        # Validate provided ratios
        ratio_sum = sum(flip_ratios.values())
        if abs(ratio_sum - 1.0) > 1e-9:
            raise ValueError(f"flip_ratios must sum to 1.0, got {ratio_sum} from {flip_ratios}")
        for label in flip_ratios:
            if label not in affected_labels:
                raise ValueError(f"flip_ratios key {label} not in affected_labels {affected_labels}")
    
    # --- Allocate exact flip counts per class ---
    # Non-degeneracy ceiling: each class keeps at least 1 sample
    max_flippable = {label: len(class_indices[label]) - 1 for label in flip_ratios}
    
    class_n_flips = {}
    for label, ratio in flip_ratios.items():
        if ratio == 0.0:
            class_n_flips[label] = 0
        else:
            desired = int(round(ratio * n_total_flips))
            class_n_flips[label] = min(desired, max(0, max_flippable[label]))
    
    # NO redistribution. If a class caps out, total flips are simply fewer
    # than requested. The ratio is the hard constraint.
    
    # --- Execute flips via random sampling (exact counts, no replacement) ---
    for label, n_flips in class_n_flips.items():
        if n_flips > 0:
            idx = class_indices[label]
            chosen = np.random.choice(idx, size=n_flips, replace=False)
            flip_mask[chosen] = True
    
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
    feature_stds = {}       # empirical std of each noised feature (before noise)
    actual_noise_stds = {}  # realized std of the injected noise per feature
    
    for idx in feature_indices:
        if idx < 0 or idx >= n_features:
            raise ValueError(f"feature_index {idx} out of bounds for {n_features} features")
        
        empirical_std = np.std(X[:, idx])
        feature_stds[idx] = float(empirical_std)
        ft_noise = empirical_std * noise_scale # scaling ACCORDING to the noised feature's distribution
        if noise_distribution == "gaussian":
            noise = np.random.normal(loc=0, scale=ft_noise, size=n_samples)
        else:  # uniform
            noise = np.random.uniform(low=-ft_noise, high=ft_noise, size=n_samples)
        
        actual_noise_stds[idx] = float(np.std(noise))
        noise_matrix[:, idx] = noise
        X_noisy[:, idx] += noise
    
    return X_noisy, noise_matrix, feature_stds, actual_noise_stds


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


def inject_noise(
    X: np.ndarray = None,
    y: np.ndarray = None,
    noise_target: str = "label",
    noise_level: float = 0.0,
    label_noise_level: float = None,
    feature_noise_level: float = None,
    feature_indices: List[int] = None,
    affected_labels: List[int] = None,
    flip_ratios: dict = None,
    category_maps: dict = None,
    quantitative_noise_distribution: str = "gaussian",
    random_seed: int = None
) -> dict:
    """
    X, y: used for noise target
    noise_target: "label", "quantitative", "qualitative", or "combination".
    noise_level: float — used for single-target modes.
        - For "label" or "qualitative": flip probability [0, 1]
        - For "quantitative": noise scale (std for gaussian, half-width for uniform)
    label_noise_level: float, optional — explicit label flip probability for "combination" mode.
    feature_noise_level: float, optional — explicit feature noise scale for "combination" mode.
        When these are provided, they override noise_level for their respective noise type.
    feature_indices: list of int, optional; which features to apply noise to (for feature noise)
    affected_labels: list of int, optional; which classes are eligible for label noise.
    flip_ratios: dict, optional; {class_label: proportion} controlling what fraction of 
        total flipped labels come from each class. Must sum to 1. If None, uniform Bernoulli.
    category_maps: category mappings for qualitative noise, to determine what flips to what.
    quantitative_noise_distribution: distribution for quantitative noise, so "gaussian" or "uniform".
    random_seed: seed for reproducibility.
    """
    result = {
        "X_noisy": X.copy() if X is not None else None,
        "y_noisy": y.copy() if y is not None else None,
        "noise_info": {}
    }
    
    # Resolve effective levels: explicit per-type params override noise_level
    eff_label_level = label_noise_level if label_noise_level is not None else noise_level
    eff_feature_level = feature_noise_level if feature_noise_level is not None else noise_level
    
    if noise_target == "label" or noise_target == "combination":
        if y is None:
            raise ValueError("y is required for label noise")
        
        y_noisy, flip_mask = inject_label_noise(
            y, eff_label_level, affected_labels, 
            flip_ratios=flip_ratios, random_seed=random_seed
        )
    
        # Compute per-class actual flip rates
        per_class_flip_rates = {}
        per_class_flip_counts = {}
        for label in np.unique(y):
            class_mask = (y == label)
            n_class = int(np.sum(class_mask))
            n_flipped = int(np.sum(flip_mask[class_mask]))
            per_class_flip_rates[int(label)] = n_flipped / n_class if n_class > 0 else 0.0
            per_class_flip_counts[int(label)] = n_flipped

        result["y_noisy"] = y_noisy
        result["noise_info"] = {
            "target": "label",
            "target_level": eff_label_level,
            "flip_ratios": flip_ratios,
            "true_flip_rate_overall": compute_actual_flip_rate(y, y_noisy),
            "true_flip_rate_per_class": per_class_flip_rates,
            "flip_counts_per_class": per_class_flip_counts,
            "n_flipped": int(np.sum(flip_mask)),
        }
    
    if noise_target == "quantitative" or noise_target == "combination":
        if X is None:
            raise ValueError("X is required for quantitative noise")
        X_noisy, noise_matrix, feature_stds, actual_noise_stds = inject_quantitative_noise(
            X, eff_feature_level, feature_indices, 
            quantitative_noise_distribution, random_seed
        )
        # Compute realized scale factor per feature: actual_noise_std / feature_std
        # This is directly comparable to the requested noise_level
        actual_scale_per_feature = {}
        for idx in actual_noise_stds:
            if feature_stds[idx] > 0:
                actual_scale_per_feature[idx] = actual_noise_stds[idx] / feature_stds[idx]
            else:
                actual_scale_per_feature[idx] = float('inf') if actual_noise_stds[idx] > 0 else 0.0
        
        result["X_noisy"] = X_noisy
        result["noise_info"].update({
            "distribution": quantitative_noise_distribution,
            "scale": eff_feature_level,
            "feature_indices": feature_indices if feature_indices else "all",
            "magnitude_stats": compute_noise_diff(X, X_noisy),
            "feature_stds": feature_stds,
            "actual_noise_stds": actual_noise_stds,
            "actual_scale_per_feature": actual_scale_per_feature,
        })
    
    if noise_target not in ("label", "quantitative", "combination"):
        raise ValueError(f"noise_target must be 'label', 'quantitative', or 'combination', got {noise_target}")
    
    return result
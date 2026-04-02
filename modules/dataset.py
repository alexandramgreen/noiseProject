import numpy as np
from typing import Tuple, Union, List

'''
Synthetic dataset generation:
* Two classes with configurable imbalance
* N Gaussian-distributed features (inferred from mean list length)
* Per-feature standard deviations (or a single scalar applied to all)
'''
def generate_gaussian_feature(
    n_samples: int,
    class_0_mean: list,
    class_1_mean: list,
    class_std: Union[float, List[float]],
    maj_percentage: float,
    random_seed: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    class_0_mean, class_1_mean: lists of per-feature means. Must be the same length.
        The length determines the number of features.
    class_std: either a single float (applied to all features) or a list of floats
        with one stdev per feature. Must match length of mean lists if a list.
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    # Infer feature count and validate
    n_features = len(class_0_mean)
    if len(class_1_mean) != n_features:
        raise ValueError(
            f"class_0_mean has {n_features} features but class_1_mean has {len(class_1_mean)}. "
            f"They must be the same length."
        )
    
    # Normalize class_std to a per-feature array
    if isinstance(class_std, (int, float)):
        std_array = np.full(n_features, float(class_std))
    else:
        if len(class_std) != n_features:
            raise ValueError(
                f"class_std has {len(class_std)} values but mean lists have {n_features} features. "
                f"Provide one stdev per feature, or a single scalar."
            )
        std_array = np.array(class_std, dtype=float)
    
    maj_class = int(n_samples * maj_percentage)
    min_class = int(n_samples * (1 - maj_percentage))
    total = maj_class + min_class
    
    # Generate class 0
    X_class_0 = np.random.normal(
        loc=class_0_mean,
        scale=std_array,
        size=(maj_class, n_features)
    )
    y_class_0 = np.zeros(maj_class, dtype=int)
    
    # Generate class 1
    X_class_1 = np.random.normal(
        loc=class_1_mean,
        scale=std_array,
        size=(min_class, n_features)
    )
    y_class_1 = np.ones(min_class, dtype=int)
    
    # Combine and shuffle
    X = np.vstack([X_class_0, X_class_1])
    y = np.concatenate([y_class_0, y_class_1])
    
    shuffle_idx = np.random.permutation(total)
    X = X[shuffle_idx]
    y = y[shuffle_idx]
    
    return X, y
import numpy as np
from typing import Tuple

'''
Starting method: 
* Balanced classes
* Single quantitative feature
* Classes have equal stdev
'''
def generate_gaussian_feature(
    n_samples: int,
    class_0_mean: list,
    class_1_mean: list,
    class_std: float,
    random_seed: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    if random_seed is not None:
        np.random.seed(random_seed)
    
    n_per_class = n_samples // 2
    
    # Generate class 0
    X_class_0 = np.random.normal(
        loc=class_0_mean,
        scale=class_std,
        size=(n_per_class, 2)
    )
    y_class_0 = np.zeros(n_per_class, dtype=int)
    
    # Generate class 1
    X_class_1 = np.random.normal(
        loc=class_1_mean,
        scale=class_std,
        size=(n_per_class, 2)
    )
    y_class_1 = np.ones(n_per_class, dtype=int)
    
    # Combine and shuffle
    X = np.vstack([X_class_0, X_class_1])
    y = np.concatenate([y_class_0, y_class_1])
    
    # Shuffle together; using indexing to keep data aligned
    shuffle_idx = np.random.permutation(n_samples - (n_samples % 2)) # in case odd number
    X = X[shuffle_idx]
    y = y[shuffle_idx]
    
    return X, y
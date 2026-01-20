import numpy as np
from typing import Dict


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tp_1 = np.sum((y_pred == 1) & (y_true == 1))
    fp_1 = np.sum((y_pred == 1) & (y_true == 0))
    fn_1 = np.sum((y_pred == 0) & (y_true == 1))
    
    tp_0 = np.sum((y_pred == 0) & (y_true == 0))
    fp_0 = np.sum((y_pred == 0) & (y_true == 1))
    fn_0 = np.sum((y_pred == 1) & (y_true == 0))
    
    precision_0 = tp_0 / (tp_0 + fp_0) if (tp_0 + fp_0) > 0 else 0.0
    precision_1 = tp_1 / (tp_1 + fp_1) if (tp_1 + fp_1) > 0 else 0.0
    
    recall_0 = tp_0 / (tp_0 + fn_0) if (tp_0 + fn_0) > 0 else 0.0
    recall_1 = tp_1 / (tp_1 + fn_1) if (tp_1 + fn_1) > 0 else 0.0
    
    f1_0 = 2 * (precision_0 * recall_0) / (precision_0 + recall_0) if (precision_0 + recall_0) > 0 else 0.0
    f1_1 = 2 * (precision_1 * recall_1) / (precision_1 + recall_1) if (precision_1 + recall_1) > 0 else 0.0
    
    f1_macro = (f1_0 + f1_1) / 2
    
    accuracy = np.mean(y_true == y_pred)
    
    return {
        "accuracy": accuracy,
        "precision_class_0": precision_0,
        "precision_class_1": precision_1,
        "recall_class_0": recall_0,
        "recall_class_1": recall_1,
        "f1_class_0": f1_0,
        "f1_class_1": f1_1,
        "f1_macro": f1_macro
    }
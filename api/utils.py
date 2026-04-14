import numpy as np

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """计算余弦距离"""
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 1.0
    return 1.0 - dot / norm
import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    # Your code here
    # pass
    soft = np.array(scores)
    soft = soft - np.max(soft)
    soft = np.exp(soft)
    return np.log(soft/np.sum(soft))
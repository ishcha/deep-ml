import math
import numpy as np

def softmax(scores: list[float]) -> list[float]:
    # Your code here
    # pass
    soft = np.array(scores)
    soft = soft - np.max(soft)
    soft = np.exp(soft)
    return soft/np.sum(soft)
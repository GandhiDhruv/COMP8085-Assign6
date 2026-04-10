import numpy as np

def normalEqn(X, y):
    """
    Computes the closed-form solution to linear regression:
       theta = (X^T * X)^(-1) * X^T * y
    """
    y_col = y.reshape(-1, 1) if y.ndim == 1 else y
    theta = np.linalg.pinv(X.T @ X) @ X.T @ y_col
    return theta

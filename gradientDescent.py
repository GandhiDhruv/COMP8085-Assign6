import numpy as np
from computeCost import computeCost

def gradientDescent(X, y, theta, alpha, num_iters):
    """
    Performs gradient descent to learn theta for single-variable linear regression.
    """
    m = len(y)  
    J_history = []

    for _ in range(num_iters):
        y_col = y.reshape(-1, 1) if y.ndim == 1 else y
        errors = (X @ theta) - y_col
        gradient = (1 / m) * (X.T @ errors)
        theta = theta - alpha * gradient
        cost = computeCost(X, y, theta)
        J_history.append(cost)

    return theta, J_history

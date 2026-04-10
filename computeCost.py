import numpy as np

def computeCost(X, y, theta):
    """
    Computes the cost of using theta as the parameter for linear regression
    to fit the data points in X and y (single-variable version).
    """
    m = len(y)  # number of training examples
    y_col = y.reshape(-1, 1) if y.ndim == 1 else y

    predictions = X @ theta
    sq_errors = (predictions - y_col) ** 2
    J = (1 / (2 * m)) * np.sum(sq_errors)
    return J

import numpy as np

def featureNormalize(X):
    """
    Normalizes the features in X. Returns a normalized version of X,
    the mean mu, and the standard deviation sigma.
    """
    X_norm = X.copy()
    mu = np.mean(X_norm, axis=0)
    sigma = np.std(X_norm, axis=0, ddof=1)  # or ddof=0

    # sigma[sigma == 0] = 1
    X_norm = (X_norm - mu) / sigma

    return X_norm, mu, sigma

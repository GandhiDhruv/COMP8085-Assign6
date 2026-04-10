import matplotlib.pyplot as plt

def plotData(X, y):
    """
    Plots the data points X and y into a new figure.
    """
    plt.figure()
    plt.plot(X, y, 'rx', markersize=10)
    plt.xlabel("Population of City in 10,000s")
    plt.ylabel("Profit in $10,000s")
    plt.title("Scatter plot of training data")

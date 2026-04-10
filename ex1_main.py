import numpy as np
import matplotlib.pyplot as plt

from warmUpExercise import warmUpExercise
from plotData import plotData
from computeCost import computeCost
from gradientDescent import gradientDescent

# Multivariate imports
from featureNormalize import featureNormalize
from computeCostMulti import computeCostMulti
from gradientDescentMulti import gradientDescentMulti
from normalEqn import normalEqn

def main():
    """
    ex1_main.py - Main file for the linear regression assignment in Python.
    (1) Single-variable linear regression
        - warmUpExercise
        - Plotting the data
        - Computing cost (computeCost)
        - Gradient descent (gradientDescent)
        - Visualizing cost function J
    (2) Multi-variable linear regression
        - featureNormalize
        - Gradient descent (gradientDescentMulti)
        - Prediction
        - Normal equations for direct solution
    """

    # ========== Part 1: Basic Function (Warm Up Exercise) ==========
    print("Running warmUpExercise...")
    A = warmUpExercise()  # Should return a 5x5 identity matrix
    print("5x5 Identity Matrix:\n", A)
    input("Press Enter to continue...\n")

    # ========== Part 2: Single-variable Linear Regression ==========
    print("Loading single-variable data (ex1data1.txt)...")
    data1 = np.loadtxt('ex1data1.txt', delimiter=',')
    # First column is population, second column is profit
    X = data1[:, 0]
    y = data1[:, 1]
    m = len(y)  # number of training examples

    # Plot data
    print("Plotting single-variable data...")
    plotData(X, y)
    plt.show(block=False)
    input("Press Enter to continue...\n")

    # Add intercept term (column of ones)
    X = X.reshape(m, 1)  # Make it a 2D column
    X = np.concatenate([np.ones((m, 1)), X], axis=1)  # shape (m,2)

    # Some gradient descent settings
    alpha = 0.01
    iterations = 1500
    theta = np.zeros((2, 1))  # shape (2,1)

    print("Testing cost function computeCost with initial theta = [0, 0]...")
    J = computeCost(X, y, theta)
    print(f"Computed cost = {J:.2f} (expected ~ 32.07)")

    print("Running Gradient Descent for single-variable data...")
    theta, J_history = gradientDescent(X, y, theta, alpha, iterations)
    print("Theta found by gradient descent:")
    print(theta)

    # Plot linear fit
    plt.figure()
    plt.plot(X[:, 1], y, 'rx')               # training data
    plt.plot(X[:, 1], X @ theta, '-')        # linear regression fit
    plt.legend(['Training data', 'Linear regression'])
    plt.show(block=False)

    # Predict values for populations of 35,000 and 70,000
    predict1 = np.array([1, 3.5]) @ theta
    predict2 = np.array([1, 7.0]) @ theta
    print(f"\nFor population = 35,000, predicted profit = {predict1.item()*10000:.2f}")
    print(f"For population = 70,000, predicted profit = {predict2.item()*10000:.2f}")

    input("Press Enter to continue...\n")

    # ========== Part 3: Visualizing the Cost Function ==========
    print("Visualizing the cost function J(theta0, theta1)...")
    theta0_vals = np.linspace(-10, 10, 100)
    theta1_vals = np.linspace(-1, 4, 100)
    J_vals = np.zeros((len(theta0_vals), len(theta1_vals)))

    for i in range(len(theta0_vals)):
        for j in range(len(theta1_vals)):
            t = np.array([[theta0_vals[i]], [theta1_vals[j]]])
            J_vals[i, j] = computeCost(X, y, t)

    J_vals = J_vals.T  # for contour

    # 3D surface plot
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    theta0_mesh, theta1_mesh = np.meshgrid(theta0_vals, theta1_vals)
    ax.plot_surface(theta0_mesh, theta1_mesh, J_vals, cmap='viridis')
    plt.title("Surface plot of J")
    plt.xlabel("theta0")
    plt.ylabel("theta1")
    plt.show(block=False)

    # Contour plot
    plt.figure()
    plt.contour(theta0_vals, theta1_vals, J_vals, levels=np.logspace(-2, 3, 20))
    plt.xlabel("theta0")
    plt.ylabel("theta1")
    plt.plot(theta[0], theta[1], 'rx')  # mark the final theta
    plt.title("Contour plot of J")
    plt.show(block=False)

    input("Press Enter to continue...\n")

    # ========== Part 4: Multi-variable Linear Regression ==========
    print("Loading multi-variable data (ex1data2.txt)...")
    data2 = np.loadtxt('ex1data2.txt', delimiter=',')
    X2 = data2[:, 0:2]  # house size, number of bedrooms
    y2 = data2[:, 2]    # house price
    m2 = len(y2)

    print("First 10 examples from the dataset:")
    for i in range(10):
        print(f"X = {X2[i]}, y = {y2[i]}")

    input("Press Enter to perform feature normalization...\n")

    # 1) Feature normalization
    X2_norm, mu, sigma = featureNormalize(X2)

    # Add intercept term
    X2_norm = np.concatenate([np.ones((m2, 1)), X2_norm], axis=1)
    print("\nRunning gradient descent for multi-variable data...")
    alpha = 0.01
    iterations = 400
    theta2 = np.zeros((X2_norm.shape[1], 1))  # shape (3,1) if 2 features + 1 intercept

    theta2, J_history2 = gradientDescentMulti(X2_norm, y2, theta2, alpha, iterations)
    print("Theta found by gradient descent (multi-variable):")
    print(theta2.flatten())

    # Estimate the price of a 1650 sq-ft, 3 br house
    example_house = np.array([1650, 3])
    # normalize
    example_house_norm = (example_house - mu) / sigma
    example_house_norm = np.concatenate([np.array([1]), example_house_norm])
    price = example_house_norm @ theta2
    print(f"Predicted price of a 1650 sq-ft, 3 br house (using gradient descent): {price.item():.2f}")

    input("Press Enter to use the normal equations...\n")

    # 2) Solve with the Normal Equations
    X2_with_intercept = np.concatenate([np.ones((m2, 1)), X2], axis=1)
    theta_normal = normalEqn(X2_with_intercept, y2)
    print("Theta found by normal equations:")
    print(theta_normal.flatten())

    # Predict the price of the same 1650 sq-ft, 3 br house
    example_house_w_intercept = np.array([1, 1650, 3])
    price_normal = example_house_w_intercept @ theta_normal
    print(f"Predicted price of a 1650 sq-ft, 3 br house (using normal eqn): {price_normal.item():.2f}")

    print("\nDone! Close the plots to finish.")

if __name__ == "__main__":
    main()

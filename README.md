# Assignment 5: Part One- Linear Regression 
## Overview
In this assignment, you will implement linear regression in Python to:

- Predict food truck profits based on the population of a city (single-variable regression).
- Predict housing prices based on multiple features of a house (multi-variable regression).

We will work step-by-step, ensuring you learn how to:

- Load and visualize data.
- Compute the cost function for linear regression.
- Run gradient descent to optimize parameters.
- Use the normal equations (closed-form solution) for multi-variable linear regression.
By the end, you will be able to train a linear regression model and make predictions on unseen inputs.

## Data Files
- ex1data1.txt: contains population (column 1) and profit (column 2).
- ex1data2.txt: contains house size (column 1), number of bedrooms (column 2), and price (column 3).


## Instruction
Install Python 3 and any required libraries (e.g., NumPy, Matplotlib) if not already installed:

```
pip install numpy matplotlib
```

Open a terminal (or Anaconda Prompt, etc.) and navigate into the linear_regression_assignment/ folder.
Run the main script:

```
python ex1_main.py
```

Follow the prompts. 

The script will pause at key points (if input("Press Enter...") is used). After each part, press Enter to proceed.

You will edit certain .py files (computeCost.py, gradientDescent.py, computeCostMulti.py,featureNormalize.py, gradientDescentMulti.py, normalEqn.py ) by filling in the TODO sections.

Re-run ex1_main.py to check your results. If everything is correct, you should see:

- A reasonable cost value (e.g., ~32.07 for single-variable with initial theta).
- Gradient descent converging to a nonzero theta.
- Plots of the cost function over a grid or at each iteration.

Feel free to add print statements, plots, or other debugging as needed.


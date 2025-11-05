# Flam R&D / AI Assignment

This repository contains the solution for the Flam R&D / AI developer assignment.

## Project Files

* `solve_curve.py`: The Python script to find the unknown parameters.
* `xy_data.csv`: The provided data points.
* `final_fit_modular.png`: A plot of the original data vs. the fitted curve.

## Acknowledgements

The methodology, optimization strategy, and modular code structure for this solution were developed in collaboration with Google's AI assistant. The AI provided assistance in:

1.  Formulating the problem as a numerical optimization task.
2.  Writing the Python code using the `scipy.optimize.minimize` library.
3.  Defining the L1 distance objective function.
4.  Refactoring the code into a modular and readable format.
5.  Generating the final LaTeX submission string.

## Submission

Here is the final LaTeX equation with the found parameters:

\left(t*\cos(0.4907585930662745)-e^{0.021388769325286324\left|t\right|}\cdot\sin(0.3t)\sin(0.4907585930662745)\ +54.90078409754337,42+\ t*\sin(0.4907585930662745)+e^{0.021388769325286324\left|t\right|}\cdot\sin(0.3t)\cos(0.4907585930662745)\right)
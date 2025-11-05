import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import time

# --- Module 1: Data Loading ---

def load_data(file_path):
    """
    Loads the x, y data from the specified CSV file.
    """
    try:
        data = pd.read_csv(file_path)
        x_data = data['x'].values
        y_data = data['y'].values
        print(f"Successfully loaded {len(x_data)} data points from '{file_path}'.")
        return x_data, y_data
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return None, None
    except Exception as e:
        print(f"An error occurred while loading data: {e}")
        return None, None

# --- Module 2: t-Value Generation ---

def generate_t_values(num_points, t_min=6, t_max=60):
    """
    Generates a uniform array of t-values.
    """
    if num_points > 1:
        return np.linspace(t_min, t_max, num_points)
    return np.array([t_min])

# --- Module 3: Parametric Equation Calculation ---

def calculate_predicted_curve(params, t_values):
    """
    Calculates the predicted x and y values based on the parametric equations.
    """
    theta_rad, M, X = params
    
    exp_term = np.exp(M * np.abs(t_values))
    sin_term = np.sin(0.3 * t_values)
    
    x_pred = t_values * np.cos(theta_rad) - exp_term * sin_term * np.sin(theta_rad) + X
    y_pred = 42 + t_values * np.sin(theta_rad) + exp_term * sin_term * np.cos(theta_rad)
    
    return x_pred, y_pred

# --- Module 4: Objective Function (L1 Error) ---

def objective_function(params, t_values, x_data, y_data):
    """
    Calculates the L1 distance (sum of absolute errors) 
    between predicted and actual data.
    """
    # Calculate predicted values
    x_pred, y_pred = calculate_predicted_curve(params, t_values)
    
    # Calculate L1 distance
    l1_distance = np.sum(np.abs(x_data - x_pred) + np.abs(y_data - y_pred))
    
    return l1_distance

# --- Module 5: Optimization ---

def run_optimization(x_data, y_data, t_values):
    """
    Runs the minimization process to find the optimal parameters.
    """
    # 1. Bounds for the parameters [theta_rad, M, X]
    theta_min_rad = 0.0001
    theta_max_rad = 50 * np.pi / 180
    M_min, M_max = -0.05, 0.05
    X_min, X_max = 0.0001, 100.0
    bounds = [(theta_min_rad, theta_max_rad), (M_min, M_max), (X_min, X_max)]

    # 2. Initial guess for the parameters
    initial_theta_rad = 25 * np.pi / 180
    initial_M = 0.0
    initial_X = 50.0
    initial_guess = [initial_theta_rad, initial_M, initial_X]

    print("Starting optimization... (This may take a moment)")
    
    # Pass extra args (t_values, x_data, y_data) to the objective function
    start_time = time.time()
    result = minimize(objective_function, 
                      initial_guess, 
                      args=(t_values, x_data, y_data), 
                      method='L-BFGS-B', 
                      bounds=bounds,
                      options={'disp': False, 'ftol': 1e-9})
    end_time = time.time()
    
    print(f"Optimization finished in {end_time - start_time:.2f} seconds.")
    return result

# --- Module 6: Reporting and Plotting ---

def generate_output(result, t_values, x_data, y_data):
    """
    Prints the final results and generates the comparison plot.
    """
    if not result.success:
        print("\nOptimization FAILED.")
        print(result.message)
        return

    # --- Print Results ---
    print("\nOptimization Successful!")
    optimal_params = result.x
    final_l1_distance = result.fun
    
    optimal_theta_rad = optimal_params[0]
    optimal_M = optimal_params[1]
    optimal_X = optimal_params[2]
    
    print(f"Final L1 Distance (error): {final_l1_distance}")
    print("\nFound values:")
    print(f"  theta (radians): {optimal_theta_rad}")
    print(f"  theta (degrees): {optimal_theta_rad * 180 / np.pi}")
    print(f"  M: {optimal_M}")
    print(f"  X: {optimal_X}")

    # --- Format Final Answer ---
    final_string = (
        f"\\left(t*\\cos({optimal_theta_rad})"
        f"-e^{{{optimal_M}\\left|t\\right|}}\\cdot\\sin(0.3t)\\sin({optimal_theta_rad})"
        f"\\ +{optimal_X},"
        f"42+\\ t*\\sin({optimal_theta_rad})"
        f"+e^{{{optimal_M}\\left|t\\right|}}\\cdot\\sin(0.3t)\\cos({optimal_theta_rad})\\right)"
    )
    
    print("\n--- Submission Format ---")
    print(final_string)

    # --- Plot the Results ---
    x_pred, y_pred = calculate_predicted_curve(optimal_params, t_values)
    
    plt.figure(figsize=(10, 6))
    plt.plot(x_data, y_data, 'bo', markersize=2, label='Original Data Points')
    plt.plot(x_pred, y_pred, 'r-', linewidth=2, label='Fitted Curve')
    plt.title('Comparison of Original Data and Fitted Curve')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True)
    
    # This line saves the plot, which is how it gets "displayed" to you
    plt.savefig('final_fit_modular.png')
    plt.close()
    
    print("\nFinal fit visualization saved to 'final_fit_modular.png'.")

# --- Main execution ---

if __name__ == "__main__":
    
    # 1. Load Data
    data_file = 'xy_data.csv'
    x_data, y_data = load_data(data_file)
    
    if x_data is not None:
        # 2. Generate t-values
        t_values = generate_t_values(len(x_data))
        
        # 3. Run Optimization
        optimization_result = run_optimization(x_data, y_data, t_values)
        
        # 4. Generate Output
        generate_output(optimization_result, t_values, x_data, y_data)
    else:
        print("Could not proceed due to data loading error.")
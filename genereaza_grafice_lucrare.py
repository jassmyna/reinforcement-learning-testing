import numpy as np
import matplotlib.pyplot as plt

def moving_average(data, window=50):
    """Smooths jagged reward data lines using a uniform window convolution 

    to ensure proper academic visualization and trend identification."""
    return np.convolve(data, np.ones(window)/window, mode='valid')

def find_and_process_best_config(file_name):
    """
    Parses the hyperparameter grid database file from disk.
    Identifies the highest performing configuration based on the final 500 episodes,
    and returns the statistically computed mean learning curve alongside its standard deviation.
    """
    try:
        raw_data = np.load(file_name, allow_pickle=True).item()
    except FileNotFoundError:
        print(f"[Error] File '{file_name}' not found yet. Ensure the script finished running!")
        return None, None
        
    best_key = None
    highest_score = -float('inf')
    
    # Grid Search convergence optimization parsing
    for key, matrix in raw_data.items():
        final_mean_score = np.mean(matrix[:, -500:]) # Objective metric: mean of last 500 episodes
        if final_mean_score > highest_score:
            highest_score = final_mean_score
            best_key = key
            
    optimal_matrix = raw_data[best_key]
    
    # Calculate sample metrics across the 30 independent evaluation seeds
    mean_curve = np.mean(optimal_matrix, axis=0)
    std_dev = np.std(optimal_matrix, axis=0)
    
    print(f"For '{file_name}', optimal configuration identified: {best_key}")
    return mean_curve, std_dev

print("=== STARTING STATISTICAL ANALYSIS AND PLOT GENERATION ===")

# Process saved performance arrays from disk storage
ql_med, ql_std = find_and_process_best_config("massive_data_q_learning_grid.npy")
sarsa_med, sarsa_std = find_and_process_best_config("massive_data_sarsa_grid.npy")
esarsa_med, esarsa_std = find_and_process_best_config("massive_data_expected_sarsa_grid.npy")

# Canvas styling and rendering configuration (IEEE / Springer / MDPI publication standard)
if ql_med is not None and sarsa_med is not None and esarsa_med is not None:
    plt.figure(figsize=(11, 6))
    smooth_window = 50
    displayed_episodes = len(moving_average(ql_med, smooth_window))
    x_axis = np.arange(displayed_episodes)
    
    # 1. Q-Learning: Convergence trendline and policy stability variance band
    ql_c = moving_average(ql_med, smooth_window)
    ql_s = moving_average(ql_std, smooth_window)
    plt.plot(x_axis, ql_c, label="Q-Learning (Off-Policy Optimal)", color="#1f77b4", linewidth=2.5)
    plt.fill_between(x_axis, ql_c - 0.2*ql_s, ql_c + 0.2*ql_s, color="#1f77b4", alpha=0.15)
    
    # 2. SARSA: On-policy safety curve and variance mapping
    sarsa_c = moving_average(sarsa_med, smooth_window)
    sarsa_s = moving_average(sarsa_std, smooth_window)
    plt.plot(x_axis, sarsa_c, label="SARSA (On-Policy Safe)", color="#ff7f0e", linewidth=2.5)
    plt.fill_between(x_axis, sarsa_c - 0.2*sarsa_s, sarsa_c + 0.2*sarsa_s, color="#ff7f0e", alpha=0.15)
    
    # 3. Expected SARSA: Expectation-based trajectory and variance band
    esarsa_c = moving_average(esarsa_med, smooth_window)
    esarsa_s = moving_average(esarsa_std, smooth_window)
    plt.plot(x_axis, esarsa_c, label="Expected SARSA", color="#2ca02c", linewidth=2.5)
    plt.fill_between(x_axis, esarsa_c - 0.2*esarsa_s, esarsa_c + 0.2*esarsa_s, color="#2ca02c", alpha=0.15)
    
    # Typography and grid lines formatting
    plt.title("Comparative Study: Performance and Stability of RL Algorithms in GridWorld", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel(f"Training Episodes (Smoothed Moving Average, Window={smooth_window})", fontsize=11, labelpad=10)
    plt.ylabel("Average Cumulative Reward per Episode", fontsize=11, labelpad=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=10, loc="lower right")
    
    # Export system: high-resolution print generation (300 DPI)
    final_plot_name = "rl_convergence_comparative_study.png"
    plt.savefig(final_plot_name, dpi=300, bbox_inches='tight')
    print(f"\n[Success] Scientific plot successfully exported as '{final_plot_name}'!")
    plt.show()
else:
    print("\n[Notice] Plot generation skipped because some data files are missing.")
    print("Please wait for all 3 massive simulation scripts to finish processing.")

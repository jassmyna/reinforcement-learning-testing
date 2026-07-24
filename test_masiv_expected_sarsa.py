import numpy as np
import time
import os

# --- ENVIRONMENT CONFIGURATION (configurable via environment variables) ---
GRID_SIZE   = int(os.environ.get("GRID_SIZE",   15))
num_states  = GRID_SIZE * GRID_SIZE
num_actions = 4  # 0: Up, 1: Down, 2: Left, 3: Right

GOAL_POS    = (GRID_SIZE - 1, GRID_SIZE - 1)
GOAL_REWARD = float(os.environ.get("GOAL_REWARD", 500.0))
TRAP_REWARD = float(os.environ.get("TRAP_REWARD", -100.0))
STEP_COST   = float(os.environ.get("STEP_COST",   -1.0))
MAX_STEPS   = int(os.environ.get("MAX_STEPS",   300))

# Traps scale proportionally with the grid: positions expressed as fractions of GRID_SIZE
_G = GRID_SIZE
TRAPS = set([
    (_G//5,     _G//5),   (_G//5,     _G//5+1), (_G//5,     _G//5+2),
    (_G//2,     _G//2+1), (_G//2,     _G//2+2),
    (4*_G//5,   3*_G//4), (4*_G//5,   3*_G//4+1),
])

def step_gridworld(state, action):
    """MDP Transition Function: maps (State, Action) -> (Next State, Reward, Done)"""
    r, c = state // GRID_SIZE, state % GRID_SIZE
    
    # Deterministic grid movements with boundary checks
    if action == 0: r = max(r - 1, 0)
    elif action == 1: r = min(r + 1, GRID_SIZE - 1)
    elif action == 2: c = max(c - 1, 0)
    elif action == 3: c = min(c + 1, GRID_SIZE - 1)
    
    next_state = r * GRID_SIZE + c
    
    # Conditional Reward Function
    if (r, c) == GOAL_POS: return next_state, GOAL_REWARD, True
    elif (r, c) in TRAPS:  return next_state, TRAP_REWARD, False
    else:                  return next_state, STEP_COST,   False

# --- HYPERPARAMETER GRID SEARCH CONFIGURATION ---
alphas    = [0.01, 0.05, 0.1, 0.5]  # Learning rates
gammas    = [0.9, 0.95, 0.99]       # Discount factors
epsilons  = [0.05, 0.1, 0.2]        # Exploration rates
total_runs = int(os.environ.get("TOTAL_RUNS", 30))   # Statistical runs for variance suppression
episodes   = int(os.environ.get("EPISODES",  5000))  # Training duration per run

all_results = {}
t_start = time.time()

print("=== STARTING MASSIVE THEORETICAL TESTING: EXPECTED SARSA ===")
print(f"Testing a total of {len(alphas)*len(gammas)*len(epsilons)} combinations.")

combination_idx = 1
for alpha in alphas:
    for gamma in gammas:
        for epsilon in epsilons:
            key = f"a{alpha}_g{gamma}_e{epsilon}"
            combination_matrix = np.zeros((total_runs, episodes))
            
            for r_idx in range(total_runs):
                q_table = np.zeros((num_states, num_actions)) # Reset matrix
                
                for ep in range(episodes):
                    state = 0  # Reset agent to starting position (0,0)
                    done = False
                    total_r = 0
                    steps = 0
                    
                    while not done and steps < MAX_STEPS: # Ceiling to prevent infinite loops
                        # Epsilon-Greedy Policy Action Selection
                        if np.random.rand() < epsilon:
                            action = np.random.choice(num_actions) # Exploration
                        else:
                            action = np.argmax(q_table[state])     # Exploitation
                            
                        next_state, reward, done = step_gridworld(state, action)
                        
                        # Expected SARSA Update Logic:
                        # Computes the mathematically expected value under the current policy profile.
                        # It weights each action's Q-value by its choice probability under epsilon-greedy.
                        best_next = np.argmax(q_table[next_state])
                        expected_q = 0.0
                        for a in range(num_actions):
                            prob = epsilon / num_actions  # Base exploration probability
                            if a == best_next:
                                prob += (1.0 - epsilon)   # Add exploitation boost to the optimal move
                            expected_q += prob * q_table[next_state, a]
                        
                        # Expected SARSA Mathematical Update Equation
                        q_table[state, action] += alpha * (reward + gamma * expected_q - q_table[state, action])
                        
                        state = next_state
                        total_r += reward
                        steps += 1
                        
                    combination_matrix[r_idx, ep] = total_r
            
            all_results[key] = combination_matrix
            print(f"[{combination_idx}/36] Completed combination: {key} in {int(time.time() - t_start)} sec.")
            combination_idx += 1

# Export binary metrics archive
np.save("massive_data_expected_sarsa_grid.npy", all_results)
print(f"\nExpected SARSA finished! Total execution time: {(time.time() - t_start)/3600:.2f} hours.")

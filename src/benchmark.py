import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from .environment import QubitEnv
import qutip as qt
import os

def visualize(n_qubits=1, model_path=None):
    """
    Visualize a single optimal episode.
    """
    print(f"\n=== Visualizing N={n_qubits} Agent ===")
    
    if model_path is None:
        model_path = f"data/models/ppo_robust_n{n_qubits}"
        
    try:
        model = PPO.load(model_path)
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        return

    # Create Env (No noise for visualization ideal traj)
    if n_qubits == 1:
        env = QubitEnv(num_qubits=1, t1=None, max_steps=100)
    else:
        env = QubitEnv(num_qubits=2, t1=None, j_coupling=np.pi/2, crosstalk=0.05, max_steps=100)

    obs, info = env.reset()
    actions = []
    fidelities = []
    
    terminated = False
    truncated = False
    
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Unscale actions for plotting
        if n_qubits == 1:
            amp = np.clip(action[0], -1.0, 1.0) * env.max_amp
            phase = np.clip(action[1], -1.0, 1.0) * np.pi
            det = 0.0
            if len(action)>2: det=np.clip(action[2], -1.0, 1.0) * env.max_detuning
            actions.append([amp, phase, det])
        else:
            # 4D action space
            a_unscaled = []
            for i in range(4):
                if i % 2 == 0: # Amp
                    val = np.clip(action[i], -1.0, 1.0) * env.max_amp
                else: # Phase
                    val = np.clip(action[i], -1.0, 1.0) * np.pi
                a_unscaled.append(val)
            actions.append(a_unscaled)
            
        fidelities.append(info['fidelity'])
        
    actions = np.array(actions)
    times = np.arange(len(actions)) * env.dt
    
    # Plot
    if n_qubits == 1:
        _plot_1q(times, actions, fidelities)
    else:
        _plot_2q(times, actions, fidelities)
        
def _plot_1q(times, actions, fidelities):
    fig, ax = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    ax[0].plot(times, actions[:, 0], 'b', label='Amp')
    ax[0].set_ylabel('Amplitude')
    ax[0].legend()
    ax[0].grid(True)
    
    ax[1].plot(times, actions[:, 1], 'orange', label='Phase')
    ax[1].plot(times, actions[:, 2], 'green', label='Detuning')
    ax[1].set_ylabel('Angle/Freq')
    ax[1].legend()
    ax[1].grid(True)
    
    ax[2].plot(times, fidelities, 'k', label='Fidelity')
    ax[2].set_xlabel('Time (s)')
    ax[2].set_ylabel('Fidelity')
    ax[2].legend()
    ax[2].grid(True)
    
    out = "data/plots/n1_pulse.png"
    plt.tight_layout()
    plt.savefig(out)
    print(f"Saved plot to {out}")

def _plot_2q(times, actions, fidelities):
    fig, ax = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    
    # Q1
    ax[0].plot(times, actions[:, 0], 'b', label='Amp Q1')
    ax[0].plot(times, actions[:, 1], 'c--', label='Phase Q1')
    ax[0].set_ylabel('Q1')
    ax[0].legend()
    ax[0].grid(True)
    
    # Q2
    ax[1].plot(times, actions[:, 2], 'r', label='Amp Q2')
    ax[1].plot(times, actions[:, 3], 'm--', label='Phase Q2')
    ax[1].set_ylabel('Q2')
    ax[1].legend()
    ax[1].grid(True)
    
    # F
    ax[2].plot(times, fidelities, 'g', label='Fidelity')
    ax[2].set_ylabel('Fidelity')
    ax[2].set_xlabel('Time (s)')
    ax[2].grid(True)
    
    out = "data/plots/n2_pulse.png"
    plt.tight_layout()
    plt.savefig(out)
    print(f"Saved plot to {out}")

def benchmark(n_qubits=1, model_path=None):
    """
    Run Robustness Benchmark (RL vs Standard)
    """
    print(f"\n=== Benchmarking N={n_qubits} Robustness ===")
    
    if model_path is None:
        model_path = f"data/models/ppo_robust_n{n_qubits}"
        
    t1_values = np.logspace(-2, 1, 15)
    rl_scores = []
    std_scores = []
    
    print(f"{'T1':<10} | {'RL':<10} | {'Std':<10}")
    print("-"*34)
    
    for t1 in t1_values:
        # RL
        f_rl = _run_episode(n_qubits, t1, model_path)
        rl_scores.append(f_rl)
        
        # Standard
        f_std = _run_standard(n_qubits, t1)
        std_scores.append(f_std)
        
        print(f"{t1:<10.4f} | {f_rl:<10.4f} | {f_std:<10.4f}")
        
    # Plot
    plt.figure(figsize=(10, 6))
    plt.semilogx(t1_values, rl_scores, 'o-', label='RL Agent (Robust)')
    plt.semilogx(t1_values, std_scores, 's--', label='Standard Pulse/Gate')
    plt.xlabel('T1 Time (s)')
    plt.ylabel('Fidelity')
    plt.title(f'N={n_qubits} Robustness Benchmark')
    plt.grid(True, which='both')
    plt.legend()
    plt.ylim(0, 1.05)
    
    out = f"data/plots/n{n_qubits}_robustness.png"
    plt.savefig(out)
    print(f"Saved benchmark to {out}")

def _run_episode(n_qubits, t1, model_path):
    # Load model once? No, expensive to pass around.
    # We assume helper loads it or we cache it ideally.
    if n_qubits == 1:
        env = QubitEnv(num_qubits=1, t1=t1, max_steps=100)
    else:
        env = QubitEnv(num_qubits=2, t1=t1, j_coupling=np.pi/2, max_steps=100)
        
    try:
        model = PPO.load(model_path)
    except:
        return 0.0
        
    obs, _ = env.reset()
    term = False
    trunc = False
    final_f = 0
    while not (term or trunc):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        final_f = info['fidelity']
    return final_f

def _run_standard(n_qubits, t1):
    # Theoretical approx
    if n_qubits == 1:
        # Pi/2 pulse ~ 0.25s
        t_gate = 0.25
        return np.exp(-t_gate/t1)
    else:
        # 2Q Gate
        t_gate = 1.6 # Estimated from earlier
        return np.exp(-2*t_gate/t1) # Decay on both qubits

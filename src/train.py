import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from .environment import QubitEnv
import os

def train(n_qubits=1, total_timesteps=None):
    """
    Train a robust RL agent for N-qubit state preparation.
    
    Args:
        n_qubits (int): 1 or 2.
        total_timesteps (int): Override default training steps.
    """
    print(f"\n=== Starting Training for N={n_qubits} Qubits ===")
    
    # Defaults
    if n_qubits == 1:
        # N=1: Robust training (Full control Amp/Phase/Detuning)
        # Train on randomized T1
        env = QubitEnv(num_qubits=1, t1_min=0.01, t1_max=1.0, max_steps=100)
        timesteps = 50000 if total_timesteps is None else total_timesteps
        model_path = "data/models/ppo_robust_n1"
        log_path = "data/logs/ppo_n1_tensorboard/"
        
    elif n_qubits == 2:
        # N=2: Bell State training
        # Coupling J=pi/2, Crosstalk=0.05
        env = QubitEnv(num_qubits=2, t1_min=0.01, t1_max=1.0, j_coupling=np.pi/2, crosstalk=0.05, max_steps=100)
        timesteps = 100000 if total_timesteps is None else total_timesteps
        model_path = "data/models/ppo_robust_n2"
        log_path = "data/logs/ppo_n2_tensorboard/"
    else:
        raise ValueError(f"n_qubits={n_qubits} not supported")

    print(f"Environment: {env}")
    print(f"Action Space: {env.action_space}")
    print(f"Observation Space: {env.observation_space}")
    
    # Network Architecture
    if n_qubits == 2:
        policy_kwargs = dict(net_arch=[256, 256])
    else:
        policy_kwargs = dict(net_arch=[64, 64])

    # Model
    model = PPO("MlpPolicy", env, verbose=1, 
                tensorboard_log=log_path,
                policy_kwargs=policy_kwargs,
                learning_rate=3e-4)
    
    if n_qubits == 1:
        # Standard Training
        print(f"Training for {timesteps} steps...")
        model.learn(total_timesteps=timesteps)
        
    elif n_qubits == 2:
        # Curriculum Training
        import qutip as qt
        
        # Stage 1: Separable Target |11>
        # Increase duration to ensure mastery of bit-flips
        steps_s1 = int(0.33 * timesteps)
        steps_s2 = timesteps - steps_s1
        
        print(f"\n--- CURRICULUM STAGE 1: Target |11> ({steps_s1} steps) ---")
        target_11 = qt.tensor(qt.basis(2, 1), qt.basis(2, 1))
        env.set_target_state(target_11)
        
        model.learn(total_timesteps=steps_s1)
        model.save(f"{model_path}_stage1")
        
        # Stage 2: Entangled Target |Phi+>
        print(f"\n--- CURRICULUM STAGE 2: Target |Phi+> ({steps_s2} steps) ---")
        # Target |Phi+>
        b00 = qt.tensor(qt.basis(2, 0), qt.basis(2, 0))
        b11 = qt.tensor(qt.basis(2, 1), qt.basis(2, 1))
        target_phi = (b00 + b11).unit()
        env.set_target_state(target_phi)
        
        model.learn(total_timesteps=steps_s2, reset_num_timesteps=False)
        
    print("Training complete.")
    
    # Save
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    return model_path

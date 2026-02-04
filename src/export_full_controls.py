import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from .environment import QubitEnv

def export_full_pulse():
    print("Exporting Full Control Pulse...")
    env = QubitEnv(t1=None, t2=None, max_steps=100)
    
    try:
        model = PPO.load("data/models/ppo_full_agent")
    except:
        print("Model not found.")
        return
    
    obs, info = env.reset()
    terminated = False
    truncated = False
    
    data = []
    current_time = 0.0
    
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        amp = (np.clip(action[0], -1.0, 1.0) + 1.0) / 2.0 * env.max_amp
        phase = np.clip(action[1], -1.0, 1.0) * np.pi
        detuning = np.clip(action[2], -1.0, 1.0) * env.max_detuning
        omega_x = amp * np.cos(phase)
        omega_y = amp * np.sin(phase)
        data.append({
            "time_s": current_time,
            "omega_x_rad_s": omega_x,
            "omega_y_rad_s": omega_y,
            "delta_rad_s": detuning,
            "amplitude_total": amp,
            "phase_rad": phase
        })
        obs, reward, terminated, truncated, info = env.step(action)
        current_time += env.dt
        
    df = pd.DataFrame(data)
    filename = "data/exports/optimal_pulse_full.csv"
    df.to_csv(filename, index=False)
    print(f"✅ Full pulse exported to {filename}")

if __name__ == "__main__":
    export_full_pulse()

import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from .environment import QubitEnv

def export_pulse():
    print("Loading agent for export...")
    env = QubitEnv(t1=None, t2=None, max_steps=100)
    
    try:
        model = PPO.load("data/models/ppo_robust_agent")
        print("Loaded ppo_robust_agent")
    except:
        model = PPO.load("data/models/ppo_qubit_agent")
        print("Loaded ppo_qubit_agent")
    
    obs, info = env.reset()
    terminated = False
    truncated = False
    
    data = []
    current_time = 0.0
    
    print("Running optimal episode...")
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        a_amp = np.clip(action[0], -1.0, 1.0)
        a_phase = np.clip(action[1], -1.0, 1.0)
        omega = (a_amp + 1.0) / 2.0 * env.max_amp
        phi = a_phase * np.pi
        omega_x = omega * np.cos(phi)
        omega_y = omega * np.sin(phi)
        delta = env.sim.detuning
        data.append({
            "time_s": current_time,
            "omega_x_rad_s": omega_x,
            "omega_y_rad_s": omega_y,
            "delta_rad_s": delta,
            "amplitude_total": omega,
            "phase_rad": phi
        })
        obs, reward, terminated, truncated, info = env.step(action)
        current_time += env.dt
        
    df = pd.DataFrame(data)
    filename = "data/exports/optimal_pulse.csv"
    df.to_csv(filename, index=False)
    print(f"\n✅ Pulse sequence exported to {filename}")
    print("First 5 steps:")
    print(df.head())
    print(f"\nTotal Pulse Duration: {current_time:.2f} s")
    print(f"Final Fidelity: {info['fidelity']:.4f}")

if __name__ == "__main__":
    export_pulse()

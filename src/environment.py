import gymnasium as gym
from gymnasium import spaces
import numpy as np
import qutip as qt
from .simulation import QubitSimulation

class QubitEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, num_qubits=1, target_state=None, max_steps=100, t1=None, t2=None, t1_min=None, t1_max=None, j_coupling=0.0, crosstalk=0.0):
        super(QubitEnv, self).__init__()
        
        self.num_qubits = num_qubits
        self.t1_min = t1_min
        self.t1_max = t1_max
        self.t2 = t2
        self.j_coupling = j_coupling
        self.crosstalk = crosstalk
        self.max_steps = max_steps
        
        # Initial Physics simulation
        initial_t1 = t1
        if self.t1_min is not None:
             initial_t1 = (self.t1_min + self.t1_max) / 2.0
             
        self.sim = QubitSimulation(num_qubits=num_qubits, t1=initial_t1, t2=t2, J=j_coupling, crosstalk=crosstalk)
        
        # Define Spaces & Targets
        if self.num_qubits == 1:
            # Target: |+>
            if target_state is None:
                self.target_state = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
            else:
                self.target_state = target_state
                
            # Action Is: [Amp, Phase, Detuning]
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
            # Obs Is: Bloch [x, y, z]
            self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
            
        elif self.num_qubits == 2:
            # Target: Bell State |Phi+>
            if target_state is None:
                # Use tensor product to match simulation dims [[2, 2], [1, 1]]
                b00 = qt.tensor(qt.basis(2, 0), qt.basis(2, 0))
                b11 = qt.tensor(qt.basis(2, 1), qt.basis(2, 1))
                self.target_state = (b00 + b11).unit()
            else:
                self.target_state = target_state
                
            # Action Is: [Amp1, Phase1, Amp2, Phase2] (Detuning implicitly 0 for now)
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
            # Obs Is: Density Matrix (32 floats)
            self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(32,), dtype=np.float32)
            
        # Limits
        self.max_amp = 2.0 * np.pi 
        self.max_detuning = 2.0 * np.pi
        self.dt = 0.1 
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Domain Randomization
        if self.t1_min is not None and self.t1_max is not None:
            new_t1 = np.random.uniform(self.t1_min, self.t1_max)
            # Re-init sim
            self.sim = QubitSimulation(num_qubits=self.num_qubits, t1=new_t1, t2=self.t2, 
                                     J=self.j_coupling, crosstalk=self.crosstalk)
        
        self.current_step = 0
        obs_raw = self.sim.reset()
        
        return self._format_obs(obs_raw), {}
        
    def _format_obs(self, obs_raw):
        if self.num_qubits == 1:
            return obs_raw.astype(np.float32)
        else:
            # obs_raw is density matrix (complex)
            flat = obs_raw.flatten()
            return np.concatenate([flat.real, flat.imag]).astype(np.float32)

    def step(self, action):
        # Parse Action
        controls = []
        
        if self.num_qubits == 1:
            # Action: [Amp, Phase, Detuning]
            # Amp: Zero-centered [-max, max] so init is 0
            amp = np.clip(action[0], -1.0, 1.0) * self.max_amp 
            phase = np.clip(action[1], -1.0, 1.0) * np.pi
            
            detuning = 0.0
            if len(action) > 2:
                detuning = np.clip(action[2], -1.0, 1.0) * self.max_detuning
            
            controls.append({'amp': amp, 'phase': phase, 'detuning': detuning})
            
        elif self.num_qubits == 2:
            # Q1: Amp, Phase
            amp1 = np.clip(action[0], -1.0, 1.0) * self.max_amp
            phase1 = np.clip(action[1], -1.0, 1.0) * np.pi
            controls.append({'amp': amp1, 'phase': phase1})
            
            # Q2: Amp, Phase
            amp2 = np.clip(action[2], -1.0, 1.0) * self.max_amp
            phase2 = np.clip(action[3], -1.0, 1.0) * np.pi
            controls.append({'amp': amp2, 'phase': phase2})
            
        # Evolve
        self.sim.evolve(controls, self.dt)
        
        # Reward
        fidelity = self.sim.get_fidelity(self.target_state)
        
        reward = fidelity
        terminated = False
        truncated = False
        
        # Thresholds
        threshold = 0.99 if self.num_qubits == 1 else 0.98
        
        if fidelity > threshold:
            reward += 10.0
            terminated = True
            
        self.current_step += 1
        if self.current_step >= self.max_steps:
            truncated = True
            
        info = {"fidelity": fidelity}
        
        obs_raw = self.sim.get_observation()
        return self._format_obs(obs_raw), reward, terminated, truncated, info
        
    def set_target_state(self, target_state):
        """
        Update the target state for curriculum learning.
        """
        if not isinstance(target_state, qt.Qobj):
            pass # Maybe convert? For now assume it's created correctly outside
            
        self.target_state = target_state
        print(f"Environment Target State updated.")
        
    def render(self):
        pass

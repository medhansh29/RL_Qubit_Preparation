import numpy as np
import qutip as qt

class QubitSimulation:
    def __init__(self, num_qubits=1, t1=None, t2=None, detuning=0.0, J=0.0, crosstalk=0.0):
        """
        Initialize Qubit Simulation (1 or 2 Qubits).
        
        Args:
            num_qubits (int): Number of qubits (1 or 2).
            t1 (float): Relaxation time (s).
            t2 (float): Dephasing time (s).
            detuning (float): Detuning from resonance (rad/s) for Qubit 1 (and 2 if applicable).
            J (float): Ising coupling strength (rad/s). H_int = J * Sz1 * Sz2 (only for N=2).
            crosstalk (float): Cross-talk factor epsilon (only for N=2).
        """
        self.num_qubits = num_qubits
        self.t1 = t1
        self.t2 = t2
        self.detuning = detuning
        self.J = J
        self.crosstalk = crosstalk
        
        # Define Operators
        if self.num_qubits == 1:
            self._init_1q()
        elif self.num_qubits == 2:
            self._init_2q()
        else:
            raise ValueError("Only 1 or 2 qubits supported.")
            
        self.reset()
        
    def _init_1q(self):
        # System H0
        self.H0 = -0.5 * self.detuning * qt.sigmaz()
        
        # Control Ops
        self.ops = [{
            'sx': 0.5 * qt.sigmax(),
            'sy': 0.5 * qt.sigmay(),
            'sz': 0.5 * qt.sigmaz(),
            'sm': qt.destroy(2)
        }]
        
        # Collapse Ops
        self.c_ops = []
        if self.t1 and self.t1 > 0:
            self.c_ops.append(np.sqrt(1.0/self.t1) * self.ops[0]['sm'])
        if self.t2 and self.t2 > 0:
            self.c_ops.append(np.sqrt(1.0/(2*self.t2)) * 2 * self.ops[0]['sz']) # sz is 0.5*sigmaz, so 2*sz is sigmaz
            
    def _init_2q(self):
        # Tensor Operators
        # Q1: X I, Y I, Z I
        # Q2: I X, I Y, I Z
        self.ops = []
        
        # Qubit 1 ops
        self.ops.append({
            'sx': qt.tensor(qt.sigmax(), qt.qeye(2)),
            'sy': qt.tensor(qt.sigmay(), qt.qeye(2)),
            'sz': qt.tensor(qt.sigmaz(), qt.qeye(2)),
            'sm': qt.tensor(qt.destroy(2), qt.qeye(2))
        })
        
        # Qubit 2 ops
        self.ops.append({
            'sx': qt.tensor(qt.qeye(2), qt.sigmax()),
            'sy': qt.tensor(qt.qeye(2), qt.sigmay()),
            'sz': qt.tensor(qt.qeye(2), qt.sigmaz()),
            'sm': qt.tensor(qt.qeye(2), qt.destroy(2))
        })
        
        # Static Hamiltonian parts
        # Interaction: J * Z1 * Z2
        self.H_int = self.J * self.ops[0]['sz'] * self.ops[1]['sz'] # Note: ops['sz'] is sigmaz (no 0.5 here? wait, checking qutip)
        # Using qt.sigmaz() directly above, so ops['sz'] is sigmaz.
        # Check standard Ising convention: J * sigma_z * sigma_z. Yes.
        
        # Collapse Ops (Assumed independent noise)
        self.c_ops = []
        for i in range(2):
            if self.t1 and self.t1 > 0:
                self.c_ops.append(np.sqrt(1.0/self.t1) * self.ops[i]['sm'])
            if self.t2 and self.t2 > 0:
                self.c_ops.append(np.sqrt(1.0/(2*self.t2)) * self.ops[i]['sz']) 

    def reset(self):
        if self.num_qubits == 1:
            self.state = qt.basis(2, 0)
        else:
            self.state = qt.tensor(qt.basis(2, 0), qt.basis(2, 0))
        return self.get_observation()

    def evolve(self, controls, duration, steps=100):
        """
        Args:
            controls (list): List of dicts for each qubit control.
                             [{'amp': a1, 'phase': p1, 'detuning': d1}, ...]
        """
        if duration <= 0:
            return self.state
            
        H = 0
        
        if self.num_qubits == 1:
            # H = H0 + Control
            c = controls[0]
            # Dynamic detuning if provided, else static
            det = c.get('detuning', self.detuning)
            H0 = -0.5 * det * qt.sigmaz()
            
            amp = c.get('amp', 0.0)
            phase = c.get('phase', 0.0)
            
            # H_drive = Omega/2 * (cos(phi)X + sin(phi)Y)
            H_drive = (amp / 2.0) * (np.cos(phase) * qt.sigmax() + np.sin(phase) * qt.sigmay())
            H = H0 + H_drive
            
        elif self.num_qubits == 2:
            # H = H_int + H_d1 + H_d2 (with crosstalk)
            H = self.H_int
            
            # Q1 Drive (Direct + Leakage to Q2)
            c1 = controls[0]
            amp1 = c1.get('amp', 0.0)
            phi1 = c1.get('phase', 0.0)
            
            # Direct Q1
            # Using ops[0]['sx'] which is X x I
            # 0.5 * amp * (cos(phi)X + sin(phi)Y)
            # wait, ops['sx'] is sigma_x.
            
            term1 = (amp1 / 2.0) * (np.cos(phi1) * self.ops[0]['sx'] + np.sin(phi1) * self.ops[0]['sy'])
            # Leakage to Q2
            leak1 = (self.crosstalk * amp1 / 2.0) * (np.cos(phi1) * self.ops[1]['sx'] + np.sin(phi1) * self.ops[1]['sy'])
            
            # Q2 Drive (Direct + Leakage to Q1)
            c2 = controls[1]
            amp2 = c2.get('amp', 0.0)
            phi2 = c2.get('phase', 0.0)
            
            term2 = (amp2 / 2.0) * (np.cos(phi2) * self.ops[1]['sx'] + np.sin(phi2) * self.ops[1]['sy'])
            leak2 = (self.crosstalk * amp2 / 2.0) * (np.cos(phi2) * self.ops[0]['sx'] + np.sin(phi2) * self.ops[0]['sy'])
            
            H += term1 + leak1 + term2 + leak2
            
        tlist = np.linspace(0, duration, steps)
        result = qt.mesolve(H, self.state, tlist, c_ops=self.c_ops)
        self.state = result.states[-1]
        
        return self.state

    def get_observation(self):
        if self.num_qubits == 1:
            # Return Bloch coordinates
            return self.get_bloch_coordinates()
        else:
            # Return Density Matrix
            return self.get_density_matrix()

    def get_bloch_coordinates(self):
        x = qt.expect(qt.sigmax(), self.state)
        y = qt.expect(qt.sigmay(), self.state)
        z = qt.expect(qt.sigmaz(), self.state)
        return np.array([x, y, z])
        
    def get_density_matrix(self):
        if self.state.isket:
            rho = qt.ket2dm(self.state)
        else:
            rho = self.state
        return rho.full()
        
    def get_fidelity(self, target_state):
        if not isinstance(target_state, qt.Qobj):
            target_state = qt.Qobj(target_state)
            
        return qt.fidelity(self.state, target_state)**2


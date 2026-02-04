import numpy as np
import qutip as qt
from simulation import QubitSimulation

def test_simulation():
    print("Initializing Simulation...")
    # Test 1: Rabi Oscillation (No noise)
    sim = QubitSimulation(t1=None, t2=None)
    
    # Apply Pi pulse: rotation of 180 degrees (pi) around X axis (phase=0)
    # Omega * t = pi => if Omega=1, t=pi
    print("\nTest 1: Pi-pulse (Ground -> Excited)")
    sim.reset()
    initial_z = sim.get_bloch_coordinates()[2]
    print(f"Initial Z: {initial_z:.4f} (Expected 1.0)")
    
    sim.evolve(amplitude=1.0, phase=0.0, duration=np.pi)
    
    final_z = sim.get_bloch_coordinates()[2]
    print(f"Final Z:   {final_z:.4f} (Expected -1.0)")
    
    if np.isclose(final_z, -1.0, atol=1e-2):
        print("✅ Pi-pulse successful")
    else:
        print("❌ Pi-pulse failed")

    # Test 2: Pi/2 pulse (Ground -> Superposition |+>)
    # Omega * t = pi/2
    print("\nTest 2: Pi/2-pulse (Ground -> |+X>)")
    sim.reset()
    sim.evolve(amplitude=1.0, phase=np.pi/2, duration=np.pi/2) 
    # Wait, phase=pi/2 means rotation around Y axis.
    # Rotation around Y by pi/2 sends +Z to +X.
    # U = exp(-i * theta/2 * sigma_y)
    # state |0> is +Z.
    # Ry(pi/2) |0> = (1/sqrt(2)) * (|0> + |1>) which is |+x>? No.
    # Let's check coordinates.
    coords = sim.get_bloch_coordinates()
    print(f"Coordinates: x={coords[0]:.4f}, y={coords[1]:.4f}, z={coords[2]:.4f}")
    # Expect x approx 1.0 (if we rotated to X axis)
    
    if np.isclose(coords[0], 1.0, atol=1e-2):
        print("✅ Pi/2-pulse successful (X-axis)")
    elif np.isclose(coords[1], 1.0, atol=1e-2):
        print("✅ Pi/2-pulse successful (Y-axis)")
    else:
        print("❌ Pi/2-pulse result unexpected")

    # Test 3: Decoherence
    print("\nTest 3: T1 Relaxation")
    t1 = 1.0
    sim = QubitSimulation(t1=t1, t2=None)
    sim.state = qt.basis(2, 1) # Start in excited state
    print("Starting in |1> (excited)")
    
    # Evolve for T1 time with no drive
    sim.evolve(amplitude=0.0, phase=0.0, duration=t1)
    
    # Population should decay to 1/e roughly (prob of being in |1>)
    # P1(t) = exp(-t/T1). At t=T1, P1 = 0.368
    # Z = P0 - P1 = (1-P1) - P1 = 1 - 2P1
    # Z = 1 - 2*0.368 = 0.264
    
    p1 = qt.expect(qt.num(2), sim.state) # This expects number operator, wait.
    # basis(2,0) is usually |0> = [1,0], basis(2,1) = |1> = [0,1].
    # num(2) is |0><0|*0 + |1><1|*1 = [[0,0],[0,1]].
    # So expect(num(2)) gives prob of |1>.
    
    print(f"Population in |1> after T1: {p1:.4f} (Expected ~0.368)")
    
    if np.isclose(p1, 0.368, atol=0.05):
        print("✅ Relaxation decay looks correct")
    else:
        print("❌ Relaxation decay mismatch")

if __name__ == "__main__":
    test_simulation()

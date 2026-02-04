import argparse
import sys
from src import train
from src import benchmark

def main():
    parser = argparse.ArgumentParser(description="RL Qubit State Preparation Pipeline (Unified)")
    
    parser.add_argument("--n_qubits", type=int, choices=[1, 2], required=True, 
                        help="Number of qubits to simulate (1=Single State Prep, 2=Bell State)")
    
    parser.add_argument("--steps", type=int, default=None,
                        help="Number of training steps (default: 50k for N=1, 200k for N=2)")
    
    parser.add_argument("--skip_train", action="store_true", 
                        help="Skip training and load existing model")
    
    args = parser.parse_args()
    
    print(f"==================================================")
    print(f"   RL Qubit Pipeline | N={args.n_qubits} Qubits")
    print(f"==================================================")
    
    # 1. Train
    if not args.skip_train:
        print("\n>>> STEP 1: TRAINING")
        model_path = train.train(n_qubits=args.n_qubits, total_timesteps=args.steps)
    else:
        print("\n>>> STEP 1: TRAINING (SKIPPED)")
        model_path = f"data/models/ppo_robust_n{args.n_qubits}"
        
    # 2. Visualize
    print("\n>>> STEP 2: VISUALIZATION")
    benchmark.visualize(n_qubits=args.n_qubits, model_path=model_path)
    
    # 3. Benchmark
    print("\n>>> STEP 3: ROBUSTNESS BENCHMARK")
    benchmark.benchmark(n_qubits=args.n_qubits, model_path=model_path)
    
    print("\n==================================================")
    print(f"Pipeline Complete. Check 'data/plots/' for results.")
    print(f"==================================================")

if __name__ == "__main__":
    main()

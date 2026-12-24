import subprocess
import sys

# Runs the whole roster in order, then builds the tables. A script that fails
# is reported and the rest carry on.
scripts = [
    'run_xgboost.py', 
    'run_svr.py', 
    'run_random_forest.py',
    'run_gat.py',
    'run_gcn.py',
    'run_mlp.py',
    'run_ensemble_parallel.py',
    'run_parallel_gat_svr.py',
    'run_sequential_gat_svr.py',
    'run_cnn.py',
    'run_sequential_gat_xgb.py',
    'run_chemberta.py',
    'build_results_tables.py'
]

for script in scripts:
    print(f"{'='*40}")
    print(f"Starting {script}...")
    print(f"{'='*40}")
    
    try:
        # We keep check=True, but wrap it in a try block so it doesn't kill the
        # main script
        subprocess.run([sys.executable, script], check=True)
        print(f"\n[SUCCESS] Finished {script}.\n")
        
    except subprocess.CalledProcessError as e:
        # This catches the error if the subprocess returns a non-zero exit code
        print(f"\n[ERROR] {script} encountered an error and exited with code {e.returncode}.")
        print("Skipping to the next script...\n")
        
    except FileNotFoundError:
        # Handy just in case there's a typo in the file list
        print(f"\n[ERROR] Could not find {script}. Skipping...\n")
        
    except Exception as e:
        # Catches any other unexpected issues
        print(f"\n[ERROR] An unexpected error occurred while running {script}: {e}")
        print("Skipping to the next script...\n")
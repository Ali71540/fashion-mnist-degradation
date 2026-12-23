"""Run the whole study in order (Run > 'run_all' in PyCharm)."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
for script in ("01_audit.py", "02_train_tree.py", "03_train_networks.py",
               "03b_calibrate_stress.py", "04_stress_test.py", "05_clustering.py",
               "06_figures.py"):
    print(f"\n=== {script} ===", flush=True)
    subprocess.run([sys.executable, str(root / script)], check=True, cwd=root)

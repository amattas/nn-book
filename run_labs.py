"""Run every experiment in a fresh process. The first failure stops the suite."""
from pathlib import Path
import subprocess, sys, os
root = Path(__file__).resolve().parent
for n in range(1, 32):
    path = root/'labs'/f'{n:02d}.py'
    print(f'\n--- {path.name} ---',flush=True)
    subprocess.run([sys.executable, str(path)],cwd=root,check=True,
                   env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
print('All 31 labs passed.')

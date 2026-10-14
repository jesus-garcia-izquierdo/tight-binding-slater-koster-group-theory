"""
run_all.py -- Reproduce every figure and numerical check of the repository.

    python run_all.py

Each script prints its own numerical validations (numerical vs analytic) and
writes a PNG into figures/.
"""

import glob
import os
import runpy
import time

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    for path in sorted(glob.glob(os.path.join(HERE, "scripts", "[0-9][0-9]_*.py"))):
        print("\n" + "=" * 78 + f"\n{os.path.basename(path)}\n" + "=" * 78)
        t0 = time.time()
        runpy.run_path(path, run_name="__main__")
        print(f"[done in {time.time() - t0:.1f} s]")

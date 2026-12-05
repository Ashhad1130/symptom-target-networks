"""Run the complete pipeline in order (about 4 minutes on a laptop, plus the first download).

    python scripts/run_all.py
"""

from __future__ import annotations

import runpy
import time
from pathlib import Path

STEPS = ["01_main_analysis.py", "02_robustness.py", "03_reliability_ceiling.py", "04_figures.py"]

if __name__ == "__main__":
    here = Path(__file__).parent
    for step in STEPS:
        t0 = time.time()
        print(f"=== {step}", flush=True)
        runpy.run_path(str(here / step), run_name="__main__")
        print(f"=== {step} done in {time.time() - t0:.0f} s", flush=True)

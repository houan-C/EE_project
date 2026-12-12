#!/usr/bin/env python3
"""Run the complete Q-F-G-PSR & Shannon-vs-Mallat-Falzon verification pipeline.

Usage:
    python QFD/verification/run_all.py
    python QFD/verification/run_all.py --skip-plots
    python QFD/verification/run_all.py --plots-only
"""

import argparse
import os
import subprocess
import sys

VERIF_DIR = os.path.dirname(os.path.abspath(__file__))

STEPS_CALC = [
    ("Step 1/2: 19-trace replay & RD verification", "verify_qfpsr.py"),
    ("Step 2/2: Expanded 4-term log-separable & 1-fps check", "verify_expanded_qfpsr.py"),
]

STEPS_PLOTS = [
    ("Plot 1/3: Unified SSIM-to-MSE RD figure (Fig 1)", "make_qfpsr_plots.py"),
    ("Plot 2/3: Expanded Q-F-G-PSR manifold figures (Figs 2-4)", "make_expanded_plots.py"),
    ("Plot 3/3: Shannon vs Mallat-Falzon figure (Fig 5)", "make_shannon_vs_mf.py"),
]


def run_step(label: str, script: str) -> None:
    print(f"\n>>> {label} ({script})")
    subprocess.run([sys.executable, os.path.join(VERIF_DIR, script)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Q-F-G-PSR verification and plot generation.")
    parser.add_argument("--skip-plots", action="store_true", help="Only run numerical verification scripts.")
    parser.add_argument("--plots-only", action="store_true", help="Only regenerate figures from cached JSON data.")
    args = parser.parse_args()

    if not args.plots_only:
        for label, script in STEPS_CALC:
            run_step(label, script)

    if not args.skip_plots:
        for label, script in STEPS_PLOTS:
            run_step(label, script)

    print("\nAll requested QFD verification steps completed.")


if __name__ == "__main__":
    main()

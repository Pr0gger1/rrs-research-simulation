"""Run all experiments from the project root.

Usage: python3 scripts/run_experiments.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim.experiments import main


if __name__ == "__main__":
    main()

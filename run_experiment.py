#!/usr/bin/env python3
"""Reproduce all results: python3 run_experiment.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
from citation_intent.cli import main
if __name__ == "__main__":
    raise SystemExit(main(["run", *sys.argv[1:]]))

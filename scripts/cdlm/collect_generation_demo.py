"""Compatibility entry point for the generation demo collector."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).parent / "demo" / "collect_generation_demo.py"),
        run_name="__main__",
    )

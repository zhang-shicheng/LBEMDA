"""Repository entry point for the revised fitting-only evaluation."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "strict_revision" / "run_strict.py"), run_name="__main__")

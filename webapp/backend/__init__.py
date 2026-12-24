"""Car Part Finder, the backend: AI search, database and staff pages on top of code/car_part_retrieval."""
import sys
from pathlib import Path

__version__ = "1.2.0"

CODE = str(Path(__file__).resolve().parents[2] / "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

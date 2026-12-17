from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from pickup_probe import check  # ty: ignore[import-not-found]

check("Breaker", 66, 73)

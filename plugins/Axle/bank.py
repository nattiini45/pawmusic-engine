"""Axle: CC0 Karoryfer swagbass, one pickup. No loop, synthetic sustain or layered takes."""

import hashlib
import sys
from pathlib import Path

common = Path(__file__).resolve().parents[1] / "common"
sys.path.insert(0, str(common))
import pickup_bank  # ty: ignore[import-not-found]  # plugins/common is added at runtime

# Tools/instruments caches the bank by this file and bankkit.py.
assert hashlib.sha256((common / "pickup_bank.py").read_bytes()).hexdigest() == "c41d65b450c44d246aea3e039c8c8e096b9ea296761ddb36788de6cf6464f88c"
pickup_bank.build(__file__, "dd949adf12267b251af374b7b8378cc0c1555065f0a5d859261e59d83e692545",
                  ["p", "f", "fff"], 0, 21)

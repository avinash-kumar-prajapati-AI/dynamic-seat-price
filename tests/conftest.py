"""
Pytest configuration for the Seat Price Adjuster test suite.

src/ is a plain script directory, not an installed package, so it isn't on
sys.path by default when pytest is invoked from the project root. Adding it
here (once, for the whole test session) lets test modules do plain
`from feature_schema import ...` / `from synthetic_gen import ...` imports
matching how src/ modules import each other.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

"""Make `import matcher` work when a script is run directly (no install step needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

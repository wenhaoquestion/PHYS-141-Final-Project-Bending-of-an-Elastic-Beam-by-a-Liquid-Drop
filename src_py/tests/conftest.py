import sys
from pathlib import Path

# parents[1] is src_py/, which contains the importable "src" package.
PY_SRC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PY_SRC_ROOT))


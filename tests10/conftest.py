import sys
from pathlib import Path
p=str(Path(__file__).resolve().parents[1]); sys.path.insert(0,p) if p not in sys.path else None

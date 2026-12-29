import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
os.environ.setdefault("AYN_PAS_D_APP", "1")      # on construit les applications nous-mêmes dans les tests

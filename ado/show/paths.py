"""Where the display's code looks for things. Standard library only, so the server runs on a bare Python."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = Path("A:/ADO-Private-Research")
DEFAULT_OUT = PRIVATE / "show"

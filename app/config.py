import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_PATH = BASE_DIR / "frontend" / "index.html"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
VAD_ENERGY_THRESHOLD = float(os.getenv("PULSEBENCH_VAD_THRESHOLD", "0.025"))

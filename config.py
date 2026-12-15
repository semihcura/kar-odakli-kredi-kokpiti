from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()  # .env dosyasını okur, anahtarı kodda asla yazmayız

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

RANDOM_STATE = 42

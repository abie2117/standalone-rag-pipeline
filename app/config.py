import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash").strip()
GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
).strip()
# Keep aligned with VECTOR(1536) in the PostgreSQL/pgvector schema.
EMBEDDING_DIMENSIONS = 1536

VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "./data/vectors.json")
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))
API_KEY = os.getenv("RAG_API_KEY", "")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_TEXT_CHARACTERS = int(os.getenv("MAX_TEXT_CHARACTERS", "100000"))

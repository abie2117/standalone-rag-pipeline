import os
from dotenv import load_dotenv

load_dotenv()

# Must match VECTOR(1536) in the PostgreSQL/pgvector schema.
EMBEDDING_DIMENSIONS = 1536

VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "./data/vectors.json")
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))
API_KEY = os.getenv("RAG_API_KEY", "")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_TEXT_CHARACTERS = int(os.getenv("MAX_TEXT_CHARACTERS", "100000"))

# Groq is optional: without a key, /ask remains in retrieval_only mode.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()

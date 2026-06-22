"""
Konfigurasi Mesin Riset - RAG + Ensemble LLM + Human-in-the-Loop
"""

# Output Types
OUTPUT_TYPES = [
    "artikel",
    "buku",
    "buku_keislaman",
    "buku_matematika",
    "buku_bahasa_arab",
    "skripsi",
    "thesis",
    "disertasi"
]

# Reference Sources (17 sources)
REFERENCE_SOURCES = [
    "scopus", "core", "semantic_scholar", "openalex", "crossref",
    "arxiv", "doaj", "base", "google_books", "pubmed",
    "google_scholar", "eric", "oatd", "plos", "ssrn",
    "researchgate", "garuda"
]

# Document Types
DOCUMENT_TYPES = [
    "buku", "book_chapter", "artikel_jurnal", "conference",
    "skripsi", "thesis", "disertasi"
]

# Theory Levels
THEORY_LEVELS = ["grand", "middle", "applied"]

# Embedding Model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# QA Model for 5W1H
QA_MODEL = "distilbert-base-cased-distilled-squad"

# LLM Models (Ensemble)
LLM_MODELS = {
    "primary": "gemini-1.5-pro",
    "fast": "groq-llama-3.3-70b",
    "backup_cloud": "openrouter-qwen-72b",
    "local_large": "qwen-2.5-7b",
    "local_small": "phi-3-mini"
}

# Folder Structure
FOLDER_STRUCTURE = {
    "input_support": "input_support",
    "input_review": "input_review",
    "output": "output",
    "theory": "theory",
    "faiss_index": "faiss_index",
    "extracted": "extracted",
    "5w1h": "5w1h",
    "logs": "logs"
}

# Constants
MAX_FILES_PER_FOLDER = 30
TOTAL_REFERENCE_DOCS = 50
RERANK_TOP_K = 15
BATCH_SIZE = 5
NUM_BATCHES = 3

# File Naming Pattern
FILE_NAMING_PATTERN = "{year}_{title}_{author}_{type}.{ext}"

# Citation Style
CITATION_STYLE = "APA7"

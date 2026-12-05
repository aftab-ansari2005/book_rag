"""Central configuration for the Book-Grounded PYQ RAG system."""

from pathlib import Path
from typing import Dict, Set

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    root_dir: Path = ROOT_DIR
    data_dir: Path = ROOT_DIR / "data"
    books_dir: Path = ROOT_DIR / "data" / "books"
    pyqs_dir: Path = ROOT_DIR / "data" / "pyqs"
    processed_dir: Path = ROOT_DIR / "data" / "processed"
    pages_dir: Path = ROOT_DIR / "data" / "processed" / "pages"
    figures_dir: Path = ROOT_DIR / "data" / "processed" / "figures"
    ocr_dir: Path = ROOT_DIR / "data" / "processed" / "ocr"
    db_dir: Path = ROOT_DIR / "data" / "db"
    sqlite_path: Path = ROOT_DIR / "data" / "db" / "corpus.sqlite"
    qdrant_path: Path = ROOT_DIR / "data" / "db" / "qdrant"
    bm25_dir: Path = ROOT_DIR / "data" / "db" / "bm25"

    # Closed corpus allow-list (Problem 1)
    allowed_books: Set[str] = Field(default_factory=lambda: {"B1", "B2", "B3", "B4"})

    # Language & OCR (English only)
    language: str = "en"
    ocr_language: str = "eng"

    # Hardware & Models (CPU + 16GB RAM defaults)
    device: str = "cpu"
    embed_model: str = "BAAI/bge-base-en-v1.5"
    embed_dim: int = 768
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"

    # Retrieval & Selection tuning knobs (§15)
    topk_dense: int = 50
    topk_bm25: int = 50
    topk_after_rrf: int = 50
    topk_rerank_keep: int = 8
    neighbour_window: int = 2
    min_score: float = 0.35
    min_avg_top3: float = 0.25
    sent_threshold: float = 0.30
    mmr_lambda: float = 0.7
    diag_min: float = 0.45
    line_budget: Dict[int, int] = Field(
        default_factory=lambda: {1: 2, 2: 3, 3: 5, 5: 8, 8: 12, 10: 16, 15: 22}
    )

    # Selector Mode ("extractive" | "llm")
    selector_mode: str = "extractive"

    # Hosted LLM API (used only for query expansion / Mode B ID-only selection)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0

    def ensure_directories(self) -> None:
        """Create all required data directories if they do not exist."""
        for path in (
            self.books_dir,
            self.pyqs_dir,
            self.pages_dir,
            self.figures_dir,
            self.ocr_dir,
            self.db_dir,
            self.qdrant_path,
            self.bm25_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()

"""RAG cho Alpha-GPT: tìm alpha tương tự bằng sentence-transformers + pgvector."""

import logging
import random
from typing import Any, Dict, List

from tradingagents.alpha.knowledge.alpha_kb_data import ALPHA_KB
from tradingagents.database.repositories import alphas as alphas_repo

log = logging.getLogger(__name__)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384 chiều, khớp cột alpha_knowledge.embedding

_model = None


def _load_model():
    global _model
    if _model is not None:
        return _model

    for lib in ("sentence_transformers", "transformers", "huggingface_hub",
                "httpx", "httpcore", "filelock"):
        logging.getLogger(lib).setLevel(logging.ERROR)

    from sentence_transformers import SentenceTransformer
    try:
        # Ưu tiên bản đã cache để không gọi HTTP mỗi lần
        _model = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    except Exception:
        log.info("[Retriever] Đang tải embedding model (chỉ lần đầu)...")
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def _embed(texts: List[str]):
    return _load_model().encode(
        texts, show_progress_bar=False, batch_size=32, normalize_embeddings=True
    )


def _content(alpha: Dict[str, Any]) -> str:
    return f"Description: {alpha.get('description', '')}. Formula: {alpha.get('formula', '')}"


def _all_alphas() -> List[Dict[str, Any]]:
    """Alpha Kakushadze có sẵn + alpha đạt chuẩn từ các lần chạy trước."""
    library = [{**a, "source": "historical_run"} for a in alphas_repo.list_library()]
    return [*ALPHA_KB, *library]


def sync_knowledge() -> None:
    """Embed alpha mới và bỏ alpha không còn dùng trong bảng alpha_knowledge."""
    wanted = {_content(a): a for a in _all_alphas()}
    stored = set(alphas_repo.knowledge_contents())

    stale = stored - wanted.keys()
    if stale:
        alphas_repo.delete_knowledge(list(stale))

    missing = [c for c in wanted if c not in stored]
    if missing:
        log.info("[Retriever] Embed %d alpha mới", len(missing))
        for content, embedding in zip(missing, _embed(missing)):
            alphas_repo.add_knowledge(content, wanted[content], embedding)


def load_alpha_kb() -> List[Dict[str, Any]]:
    """Alpha Kakushadze (dùng cho fallback alphas)."""
    return list(ALPHA_KB)


def retrieve_similar_alphas(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Top-k alpha gần query nhất; nếu không embed được thì lấy ngẫu nhiên từ KB."""
    try:
        sync_knowledge()
        return alphas_repo.search_knowledge(_embed([query])[0], limit=top_k)
    except Exception as exc:
        log.warning("[Retriever] Tìm kiếm vector thất bại, dùng mẫu ngẫu nhiên: %s", exc)
        return random.sample(ALPHA_KB, min(top_k, len(ALPHA_KB)))

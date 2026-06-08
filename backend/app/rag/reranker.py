"""Cross-Encoder Reranker: Hibrit arama sonuçlarını hassas şekilde yeniden sıralar.

İlk arama (bi-encoder / BM25) hızlı ama kaba sıralama yapar.
Cross-encoder her (soru, metin) çiftini birlikte okuyarak çok daha doğru
bir alakalılık skoru verir.

Model ilk çağrıda indirilir (~80MB) ve bellekte tutulur.
"""
import asyncio
from sentence_transformers import CrossEncoder
from app.db.database import get_karar
from app.rag.chunker import clean_text
from app.logging_config import get_logger

logger = get_logger(__name__)

# Model lazy-load: ilk çağrıda yüklenir, sonra bellekte kalır
_reranker = None

# Çok dilli cross-encoder — Türkçe dahil 14 dil destekliyor (MMARCO dataset üzerinde eğitilmiş)
MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def _get_reranker() -> CrossEncoder:
    """Reranker modelini lazy-load et."""
    global _reranker
    if _reranker is None:
        import torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info(f"Reranker modeli yükleniyor: {MODEL_NAME} (Device: {device})", extra={"model_name": MODEL_NAME, "device": device})
        _reranker = CrossEncoder(MODEL_NAME, device=device)
        logger.info("Reranker modeli hazır.")
    return _reranker


async def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    max_text_length: int = 512,
) -> list[dict]:
    """Aday kararları cross-encoder ile yeniden sırala (Asenkron).

    Args:
        query: Kullanıcı sorusu
        candidates: Hibrit arama sonuçları (her biri karar_id, daire, esas_no vs. içerir)
        top_k: Döndürülecek en iyi karar sayısı
        max_text_length: Cross-encoder'a gönderilecek metin uzunluğu (karakter)

    Returns:
        list[dict]: Rerank edilmiş sonuçlar (rerank_score eklenerek)
    """
    if not candidates:
        return []

    model = _get_reranker()

    # EŞZAMANLI DB OKUMA VE TEMİZLEME:
    async def fetch_and_prepare(cand):
        karar = await get_karar(cand["karar_id"])
        if not karar or not karar.get("metin"):
            return None, None

        text = clean_text(karar["metin"])
        # Cross-encoder için metnin ilk N karakterini al
        # Bu genelde İDDİA + GEREKÇE bölümlerini kapsar
        truncated = text[:max_text_length]
        return cand, (query, truncated)

    # Aday kararların metinlerini SQLite'dan paralel çek
    tasks = [fetch_and_prepare(cand) for cand in candidates]
    completed = await asyncio.gather(*tasks)

    pairs = []
    valid_candidates = []
    for cand, pair in completed:
        if cand:
            valid_candidates.append(cand)
            pairs.append(pair)

    if not pairs:
        return candidates[:top_k]

    # Cross-encoder ile asenkron thread havuzunda skorlama yap (CPU-bound bloke etmeyi engeller)
    scores = await asyncio.to_thread(model.predict, pairs)

    import math

    # Skorları adaylara ekle (Sigmoid ile 0-1 arasına normalize et)
    for cand, score in zip(valid_candidates, scores):
        # Cross-encoder logits döndürür, bunu %0-100 arasına çekeriz
        probability = 1 / (1 + math.exp(-float(score)))
        cand["rerank_score"] = probability

    # Rerank skoruna göre sırala (yüksek = daha alakalı)
    reranked = sorted(valid_candidates, key=lambda x: x["rerank_score"], reverse=True)

    return reranked[:top_k]

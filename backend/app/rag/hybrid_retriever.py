"""Hibrit arama: Vektör (embedding) + BM25 (keyword) sonuçlarını RRF ile birleştirir."""
import asyncio
import time
from app.rag.retriever import search_similar
from app.rag.bm25_search import search_bm25
from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)


async def hybrid_search(
    query: str,
    k: int = None,
    filter_dict: dict = None,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> list[dict]:
    """Vektör ve BM25 sonuçlarını Reciprocal Rank Fusion ile birleştirir (Asenkron).
    FastAPI'nin asenkron yapısından faydalanarak iki aramayı eşzamanlı (paralel) yapar.

    Args:
        query: Kullanıcı sorgusu
        k: Döndürülecek benzersiz karar sayısı
        filter_dict: Metadata filtresi (ör. {"daire": "..."})
        vector_weight: Vektör aramasının ağırlığı (0-1)
        bm25_weight: BM25 aramasının ağırlığı (0-1)

    Returns:
        list[dict]: Birleşik sonuçlar — her eleman karar_id, daire, esas_no, karar_no,
                    karar_tarihi, combined_score içerir. En alakalıdan en az alakalıya sıralı.
    """
    k = k or settings.top_k
    filter_daire = filter_dict.get("daire") if filter_dict else None
    year_from = filter_dict.get("year_from") if filter_dict else None
    year_to = filter_dict.get("year_to") if filter_dict else None

    t0 = time.time()
    
    # --- 1. Her iki kaynaktan EŞZAMANLI (PARALEL) arama yap ---
    vector_task = search_similar(query, k=k, filter_dict=filter_dict)
    bm25_task = search_bm25(query, k=k, filter_daire=filter_daire, year_from=year_from, year_to=year_to)
    
    # asyncio.gather ile her iki aramayı aynı anda başlatıyoruz!
    vector_results, bm25_results = await asyncio.gather(vector_task, bm25_task)
    
    t1 = time.time()
    logger.info(
        f"Parallel retrieval done in {t1-t0:.2f}s (Vector & BM25 concurrent)",
        extra={"duration": t1 - t0, "action": "hybrid_search"}
    )

    # --- 2. Vektör sonuçlarını karar bazlı grupla ---
    vector_karar_scores = {}  # karar_id -> en iyi skor
    vector_karar_meta = {}    # karar_id -> metadata

    for doc, score in vector_results:
        kid = doc.metadata.get("karar_id", "")
        if not kid:
            continue
        # Her karar için en iyi chunk skorunu tut
        if kid not in vector_karar_scores or score > vector_karar_scores[kid]:
            vector_karar_scores[kid] = score
            vector_karar_meta[kid] = {
                "karar_id": kid,
                "daire": doc.metadata.get("daire", ""),
                "esas_no": doc.metadata.get("esas_no", ""),
                "karar_no": doc.metadata.get("karar_no", ""),
                "karar_tarihi": doc.metadata.get("karar_tarihi", ""),
            }

    # --- 3. Sıralama oluştur (rank hesapla) ---
    # Vektör: skora göre sırala (yüksekten düşüğe)
    vector_ranked = sorted(vector_karar_scores.items(), key=lambda x: x[1], reverse=True)
    vector_ranks = {kid: rank + 1 for rank, (kid, _) in enumerate(vector_ranked)}

    # BM25: zaten sıralı geliyor (düşük rank = daha alakalı, FTS5 convention)
    bm25_ranks = {r["karar_id"]: rank + 1 for rank, r in enumerate(bm25_results)}
    bm25_meta = {r["karar_id"]: r for r in bm25_results}

    # --- 4. RRF (Reciprocal Rank Fusion) ---
    RRF_K = 60  # Standart RRF sabit değeri

    all_karar_ids = set(vector_ranks.keys()) | set(bm25_ranks.keys())
    combined_scores = {}

    for kid in all_karar_ids:
        rrf_vector = 0.0
        rrf_bm25 = 0.0

        if kid in vector_ranks:
            rrf_vector = vector_weight / (RRF_K + vector_ranks[kid])
        if kid in bm25_ranks:
            rrf_bm25 = bm25_weight / (RRF_K + bm25_ranks[kid])

        combined_scores[kid] = rrf_vector + rrf_bm25

    # --- 5. Birleşik sonuçları sırala ve metadata ekle ---
    sorted_results = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)

    results = []
    for kid, combined_score in sorted_results[:k]:
        # Metadata: önce vektörden al, yoksa BM25'ten
        meta = vector_karar_meta.get(kid) or {
            "karar_id": kid,
            "daire": bm25_meta[kid]["daire"] if kid in bm25_meta else "",
            "esas_no": bm25_meta[kid]["esas_no"] if kid in bm25_meta else "",
            "karar_no": bm25_meta[kid]["karar_no"] if kid in bm25_meta else "",
            "karar_tarihi": bm25_meta[kid]["karar_tarihi"] if kid in bm25_meta else "",
        }

        results.append({
            **meta,
            "combined_score": round(combined_score, 6),
            "in_vector": kid in vector_ranks,
            "in_bm25": kid in bm25_ranks,
        })

    return results

"""SQLite FTS5 üzerinden BM25 keyword araması."""
import aiosqlite
from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)


async def search_bm25(query: str, k: int = 30, filter_daire: str = None, year_from: int = None, year_to: int = None) -> list[dict]:
    """FTS5 ile BM25 keyword araması yap.

    Returns:
        list[dict]: Her eleman {karar_id, daire, esas_no, karar_no, karar_tarihi, bm25_score, snippet}
    """
    try:
        # FTS5 sorgusu oluştur
        # Kullanıcı sorgusundaki özel karakterleri temizle
        safe_query = _sanitize_fts_query(query)
        if not safe_query:
            return []

        # Dinamik WHERE koşulları oluştur
        extra_conditions = []
        params = [safe_query]

        if filter_daire:
            extra_conditions.append("k.daire = ?")
            params.append(filter_daire)
        if year_from:
            extra_conditions.append("k.karar_tarihi_sort >= ?")
            params.append(f"{year_from}-01-01")
        if year_to:
            extra_conditions.append("k.karar_tarihi_sort <= ?")
            params.append(f"{year_to}-12-31")

        extra_where = (" AND " + " AND ".join(extra_conditions)) if extra_conditions else ""

        params.append(k)

        sql = f"""
            SELECT
                k.id as karar_id,
                k.daire,
                k.esas_no,
                k.karar_no,
                k.karar_tarihi,
                kf.rank as bm25_score,
                snippet(kararlar_fts, 0, '**', '**', '...', 40) as snippet
            FROM kararlar_fts kf
            JOIN kararlar k ON k.rowid = kf.rowid
            WHERE kararlar_fts MATCH ?{extra_where}
            ORDER BY kf.rank
            LIMIT ?
        """

        async with aiosqlite.connect(settings.database_path, timeout=30.0) as conn:
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA synchronous=NORMAL;")
            conn.row_factory = aiosqlite.Row
            
            async with conn.execute(sql, params) as cursor:
                rows = await cursor.fetchall()
                
                results = []
                for row in rows:
                    results.append({
                        "karar_id": row["karar_id"],
                        "daire": row["daire"],
                        "esas_no": row["esas_no"],
                        "karar_no": row["karar_no"],
                        "karar_tarihi": row["karar_tarihi"],
                        "bm25_score": row["bm25_score"],
                        "snippet": row["snippet"],
                    })
                return results

    except Exception as e:
        logger.error(f"BM25 arama hatası: {e}", exc_info=True)
        return []


def _sanitize_fts_query(query: str) -> str:
    """FTS5 sorgusu için güvenli hale getir.

    FTS5 özel karakterleri temizler ve her kelimeyi OR ile bağlar
    böylece kısmi eşleşmeler de bulunabilir.
    """
    # Özel FTS5 karakterlerini kaldır
    special = set('(){}[]"*:^~!@#$%&+=|\\/<>,;')
    cleaned = "".join(c if c not in special else " " for c in query)

    # Kelimelere ayır, boş olanları filtrele
    words = [w.strip() for w in cleaned.split() if w.strip() and len(w.strip()) > 1]
    if not words:
        return ""

    # Her kelimeyi tırnak içine al ve OR ile bağla (daha esnek arama)
    # Ayrıca tam ifade aramayı da ekle (boost için)
    parts = [f'"{w}"' for w in words]

    # Tüm kelimeleri zorunlu kıl (AND) - Performans ve isabet için
    return " AND ".join(parts)

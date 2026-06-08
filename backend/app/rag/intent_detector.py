"""Kullanıcı niyetini tespit et: spesifik bir karar mı arıyor, yoksa genel hukuki soru mu soruyor?"""
import re
import aiosqlite
from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)


class Intent:
    GENERAL_QUESTION = "general"       # Genel hukuki soru (RAG pipeline)
    SPECIFIC_LOOKUP = "specific"       # Spesifik bir kararı bul ve getir


def detect_intent(user_message: str) -> tuple[str, dict | None]:
    """Kullanıcı mesajından niyeti tespit et.

    Returns:
        (intent_type, extracted_info)
        - GENERAL_QUESTION: ("general", None)
        - SPECIFIC_LOOKUP: ("specific", {"esas_no": "2021/123", "karar_no": ..., "daire": ...})
    """
    msg = user_message.strip()
    msg_lower = msg.lower()
    word_count = len(msg.split())

    # --- 0. Hikaye/olay anlatımı tespiti ---
    # Uzun mesajlar (>15 kelime) genellikle hikaye/olay anlatımıdır, spesifik karar aramaz
    story_indicators = [
        "ne yapabilirim", "haklarım nedir", "nasıl dava", "dava açabilir miyim",
        "başıma geldi", "başımdan geçen", "tazminat alabilir miyim",
        "sorumlu mudur", "hakkım var mı", "yapmalıyım", "mağdur oldum",
        "dolandırıldım", "kovuldum", "kovdu", "çıkardı", "ödemedi",
        "sözleşme imzaladım", "anlaşma yaptık",
    ]
    is_story = word_count > 15 or any(kw in msg_lower for kw in story_indicators)

    # --- 1. Esas No / Karar No pattern tespiti ---
    # "2021/123" formatı — yıl/numara
    no_pattern = re.findall(r'(\d{4}/\d+)', msg)

    # Esas veya karar numarası anahtar kelimeleri
    esas_keywords = ["esas no", "esas numarası", "esas:", "e.", "e:"]
    karar_keywords = ["karar no", "karar numarası", "karar:", "k.", "k:", "karar sayısı"]
    lookup_keywords = [
        "kararı getir", "kararını getir", "kararını göster", "kararı göster",
        "karar metnini", "tam metni", "tam metnini", "karar detayı",
        "bu kararı", "şu kararı", "ilgili kararı bul",
        "kararına bak", "kararına ulaş", "kararını bul",
    ]

    has_no_pattern = len(no_pattern) > 0
    has_lookup_keyword = any(kw in msg_lower for kw in lookup_keywords)
    has_esas_keyword = any(kw in msg_lower for kw in esas_keywords)
    has_karar_keyword = any(kw in msg_lower for kw in karar_keywords)

    # Hikaye ise ve açık bir karar arama talebi yoksa → genel soru
    if is_story and not has_lookup_keyword:
        return Intent.GENERAL_QUESTION, None

    # Karar numarası + açık lookup/esas/karar anahtar kelimesi varsa → spesifik arama
    if has_no_pattern and (has_lookup_keyword or has_esas_keyword or has_karar_keyword):
        info = _extract_lookup_info(msg, no_pattern)
        return Intent.SPECIFIC_LOOKUP, info

    # Sadece numara var ama kısa mesaj (<=6 kelime) — muhtemelen karar arıyor
    if has_no_pattern and word_count <= 6:
        info = _extract_lookup_info(msg, no_pattern)
        return Intent.SPECIFIC_LOOKUP, info

    # --- 2. Varsayılan: genel soru ---
    return Intent.GENERAL_QUESTION, None


def _extract_lookup_info(msg: str, no_patterns: list[str]) -> dict:
    """Mesajdan esas no, karar no ve daire bilgisini çıkar."""
    info = {"esas_no": None, "karar_no": None, "daire_hint": None, "raw_query": msg}
    msg_lower = msg.lower()

    if len(no_patterns) >= 2:
        # İki numara varsa: ilki esas, ikincisi karar
        info["esas_no"] = no_patterns[0]
        info["karar_no"] = no_patterns[1]
    elif len(no_patterns) == 1:
        # Tek numara: bağlamdan esas mı karar mı anla
        if "karar" in msg_lower and "esas" not in msg_lower:
            info["karar_no"] = no_patterns[0]
        else:
            # Varsayılan olarak esas no kabul et
            info["esas_no"] = no_patterns[0]

    return info


async def lookup_specific_karar(info: dict) -> list[dict]:
    """Spesifik karar bilgisi ile veritabanında arama yap (Asenkron).

    Returns:
        list[dict]: Bulunan kararlar (birden fazla olabilir)
    """
    try:
        conditions = []
        params = []

        if info.get("esas_no"):
            conditions.append("esas_no LIKE ?")
            params.append(f"%{info['esas_no']}%")

        if info.get("karar_no"):
            conditions.append("karar_no LIKE ?")
            params.append(f"%{info['karar_no']}%")

        async with aiosqlite.connect(settings.database_path, timeout=30.0) as conn:
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA synchronous=NORMAL;")
            conn.row_factory = aiosqlite.Row

            if not conditions:
                # Numara bulunamadıysa, raw_query ile genel arama yap
                return await _fts_fallback_search(conn, info.get("raw_query", ""))

            where = " AND ".join(conditions)
            sql = f"""
                SELECT id, daire, esas_no, karar_no, karar_tarihi, durum,
                       SUBSTR(metin, 1, 500) as snippet
                FROM kararlar
                WHERE {where}
                  AND metin IS NOT NULL AND metin != ''
                ORDER BY karar_tarihi_sort DESC
                LIMIT 20
            """
            async with conn.execute(sql, params) as cursor:
                rows = await cursor.fetchall()
                return [dict(row) for row in rows]

    except Exception as e:
        logger.error(f"Karar bulma hatası: {e}", exc_info=True)
        return []


async def _fts_fallback_search(conn, query: str) -> list[dict]:
    """FTS5 ile fallback arama (Asenkron)."""
    try:
        # Basit FTS arama
        words = [w for w in query.split() if len(w) > 1]
        if not words:
            return []
        fts_query = " OR ".join(f'"{w}"' for w in words[:5])
        sql = """
            SELECT k.id, k.daire, k.esas_no, k.karar_no, k.karar_tarihi, k.durum,
                   snippet(kararlar_fts, 0, '**', '**', '...', 30) as snippet
            FROM kararlar_fts kf
            JOIN kararlar k ON k.rowid = kf.rowid
            WHERE kararlar_fts MATCH ?
            ORDER BY kf.rank
            LIMIT 10
        """
        async with conn.execute(sql, (fts_query,)) as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
    except Exception:
        return []

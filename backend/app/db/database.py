import aiosqlite
import sqlite3
from contextlib import asynccontextmanager
from app.config import settings


@asynccontextmanager
async def get_db():
    """Asenkron SQLite veritabanı bağlantısı sağlar.
    WAL modunu aktif ederek eşzamanlı okuma ve yazma işlemlerini destekler.
    """
    async with aiosqlite.connect(settings.database_path, timeout=30.0) as conn:
        # Performans ve eşzamanlılık (concurrency) için WAL modu ve senkronizasyon ayarları
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA synchronous=NORMAL;")
        conn.row_factory = aiosqlite.Row
        try:
            yield conn
        finally:
            pass # context manager otomatik olarak kapatır


async def get_karar(karar_id: str):
    """Belirtilen karar ID'sine sahip kararı asenkron olarak döndürür."""
    async with get_db() as conn:
        async with conn.execute("SELECT * FROM kararlar WHERE id = ?", (karar_id,)) as cursor:
            row = await cursor.fetchone()
            return dict(row) if row else None


async def search_kararlar(query: str = "", daire: str = "", limit: int = 20, offset: int = 0):
    """Kararlar arasında asenkron arama yapar."""
    async with get_db() as conn:
        conditions = []
        params = []
        if query:
            conditions.append("metin LIKE ?")
            params.append(f"%{query}%")
        if daire:
            conditions.append("daire = ?")
            params.append(daire)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT id, daire, esas_no, karar_no, karar_tarihi, durum FROM kararlar {where} LIMIT ? OFFSET ?"
        async with conn.execute(sql, params + [limit, offset]) as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]


async def get_daireler():
    """Benzersiz daire isimlerini asenkron olarak döndürür."""
    async with get_db() as conn:
        async with conn.execute("SELECT DISTINCT daire FROM kararlar ORDER BY daire") as cursor:
            rows = await cursor.fetchall()
            return [row[0] for row in rows]


# ===== CHAT SESSIONS (SOHBET GEÇMİŞİ) =====

def _ensure_session_tables():
    """Sohbet tabloları yoksa oluştur (senkron başlangıç için)."""
    conn = sqlite3.connect(settings.database_path)
    try:
        # WAL modunu ilk açılışta da aktif et
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'Yeni Sohbet',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                sources TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session ON chat_messages(session_id);
        """)
        conn.commit()
    finally:
        conn.close()


# Uygulama başlangıcında tabloları senkron olarak oluştur
_ensure_session_tables()


async def list_sessions():
    """Tüm sohbet oturumlarını asenkron döndür (en yeniden eskiye)."""
    async with get_db() as conn:
        async with conn.execute(
            "SELECT id, title, created_at, updated_at FROM chat_sessions ORDER BY updated_at DESC"
        ) as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]


async def create_session(session_id: str, title: str = "Yeni Sohbet"):
    """Yeni sohbet oturumunu asenkron oluşturur."""
    async with get_db() as conn:
        await conn.execute(
            "INSERT INTO chat_sessions (id, title) VALUES (?, ?)",
            (session_id, title),
        )
        await conn.commit()
    return {"id": session_id, "title": title}


async def update_session_title(session_id: str, title: str):
    """Oturum başlığını asenkron günceller."""
    async with get_db() as conn:
        await conn.execute(
            "UPDATE chat_sessions SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (title, session_id),
        )
        await conn.commit()


async def delete_session(session_id: str):
    """Oturumu ve tüm mesajlarını asenkron siler."""
    async with get_db() as conn:
        await conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
        await conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
        await conn.commit()


async def get_session_messages(session_id: str):
    """Bir oturumun tüm mesajlarını asenkron döndürür."""
    async with get_db() as conn:
        async with conn.execute(
            "SELECT role, content, sources, created_at FROM chat_messages WHERE session_id = ? ORDER BY created_at",
            (session_id,),
        ) as cursor:
            rows = await cursor.fetchall()
            results = []
            for row in rows:
                msg = {"role": row["role"], "content": row["content"]}
                if row["sources"]:
                    import json
                    try:
                        msg["sources"] = json.loads(row["sources"])
                    except Exception:
                        pass
                results.append(msg)
            return results


async def add_message(session_id: str, role: str, content: str, sources: list = None):
    """Oturuma asenkron mesaj ekler."""
    import json
    sources_json = json.dumps(sources, ensure_ascii=False) if sources else None
    async with get_db() as conn:
        await conn.execute(
            "INSERT INTO chat_messages (session_id, role, content, sources) VALUES (?, ?, ?, ?)",
            (session_id, role, content, sources_json),
        )
        await conn.execute(
            "UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (session_id,),
        )
        await conn.commit()

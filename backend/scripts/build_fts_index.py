#!/usr/bin/env python3
"""SQLite FTS5 Full-Text Search indeksi oluşturucu.

Bu script, hpemsal.db üzerinde FTS5 virtual table oluşturur.
BM25 keyword araması bu indeks üzerinden yapılır.

Kullanım:
    python build_fts_index.py
"""
import sqlite3
import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

DB_PATH = os.getenv("DATABASE_PATH")


def main():
    print("=" * 60)
    print("🔍 FTS5 Full-Text Search İndeksi Oluşturucu")
    print("=" * 60)
    print(f"📁 DB: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)

    # Mevcut FTS tablosu varsa sil
    conn.execute("DROP TABLE IF EXISTS kararlar_fts")
    print("🗑️  Eski FTS tablosu silindi (varsa).")

    # FTS5 virtual table oluştur — content sync ile
    # content= ile ana tabloya bağlıyoruz, content_rowid= ile rowid eşliyoruz
    # Bu sayede veri duplike olmaz, FTS sadece indeks tutar
    print("\n📦 FTS5 tablosu oluşturuluyor...")
    conn.execute("""
        CREATE VIRTUAL TABLE kararlar_fts USING fts5(
            metin,
            daire,
            esas_no,
            karar_no,
            content='kararlar',
            content_rowid='rowid',
            tokenize='unicode61 remove_diacritics 2'
        )
    """)
    print("✅ FTS5 tablo yapısı oluşturuldu.")

    # Verileri FTS indeksine aktar
    print("\n🚀 Veriler indeksleniyor...")
    start = time.time()

    conn.execute("""
        INSERT INTO kararlar_fts(rowid, metin, daire, esas_no, karar_no)
        SELECT rowid, metin, daire, esas_no, karar_no
        FROM kararlar
        WHERE metin IS NOT NULL AND metin != ''
    """)
    conn.commit()

    elapsed = time.time() - start
    count = conn.execute("SELECT COUNT(*) FROM kararlar_fts").fetchone()[0]

    print(f"\n{'=' * 60}")
    print(f"✅ FTS5 indeksi tamamlandı!")
    print(f"   İndekslenen kayıt: {count:,}")
    print(f"   Süre: {elapsed:.1f} saniye")
    print(f"{'=' * 60}")

    # DB boyutunu kontrol et
    db_size = os.path.getsize(DB_PATH) / (1024 ** 3)
    print(f"   DB boyutu: {db_size:.2f} GB")

    conn.close()


if __name__ == "__main__":
    main()

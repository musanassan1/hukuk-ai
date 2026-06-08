#!/usr/bin/env python3
"""UYAP Emsal Karar Vektör İndeksi Oluşturucu

Kullanım:
    python build_index.py                    # Tüm kayıtları işle
    python build_index.py --limit 100000     # İlk 100K kaydı işle
    python build_index.py --limit 1000       # Test: ilk 1000 kayıt
    python build_index.py --batch-size 500   # Batch boyutunu ayarla

Önceden oluşturulmuş kayıtlar otomatik olarak atlanır (resume desteği).
"""
import argparse
import sqlite3
import os
import sys
import time
import re
import json
import shutil
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))
load_dotenv(Path(__file__).parent.parent / ".env")

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

DB_PATH = os.getenv("DATABASE_PATH")
CHROMA_PATH = os.getenv("CHROMA_DB_PATH")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "2500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "400"))
API_KEY = os.getenv("OPENAI_API_KEY")
PROGRESS_PATH = Path(__file__).parent.parent / "progress.json"


def clean_text(text):
    # Bu script artık doğrudan app.rag.chunker içindeki clean_text metotunu kullanmayı tercih etmeli
    # Ancak geriye dönük uyumluluk için burada da uyguluyoruz.
    if not text:
        return ""
    text = text.replace("\t", " ")
    text = text.replace("¸", "")
    text = re.sub(r"\.{4,}", "...", text)
    text = re.sub(r"(?im)^(?:BAŞKAN|ÜYE|KATİP|HAKİM|BAŞKAN V\.|ÜYE V\.)\s*:.*?(?:\n|$)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def _get_link_lists_mb(chroma_path):
    """link_lists.bin dosyasının boyutunu MB olarak döndürür."""
    try:
        for f in Path(chroma_path).rglob("link_lists.bin"):
            return f.stat().st_size / (1024 ** 2)
    except Exception:
        pass
    return 0.0


def _get_free_disk_gb(path):
    """Diskteki boş alanı GB olarak döndürür."""
    try:
        _, _, free = shutil.disk_usage(path)
        return free / (1024 ** 3)
    except Exception:
        return -1.0


def check_safeguards(chroma_path, max_link_list_gb=0.5, min_free_gb=15.0):
    # 1. Disk alanı kontrolü
    free_gb = _get_free_disk_gb(chroma_path)
    if free_gb >= 0 and free_gb < min_free_gb:
        return False, f"Yetersiz boş disk alanı: {free_gb:.2f} GB (Sınır: {min_free_gb} GB)"

    # 2. link_lists.bin boyutu kontrolü
    link_mb = _get_link_lists_mb(chroma_path)
    if link_mb / 1024 > max_link_list_gb:
        return False, f"link_lists.bin dosyası şişti: {link_mb / 1024:.2f} GB (Sınır: {max_link_list_gb} GB)"

    return True, None


def write_progress(processed, skipped, total_chunks, target, start_time, status="running"):
    """İlerleme durumunu JSON dosyasına yazar. Başka terminalden `cat progress.json` ile izlenebilir."""
    elapsed = time.time() - start_time
    new_indexed = processed - skipped
    rate = new_indexed / elapsed if elapsed > 0 else 0
    remaining = target - processed
    eta_min = remaining / rate / 60 if rate > 0 else 0
    eta_hours = eta_min / 60

    link_mb = _get_link_lists_mb(CHROMA_PATH)
    free_gb = _get_free_disk_gb(CHROMA_PATH)

    progress = {
        "status": status,
        "processed": processed,
        "skipped": skipped,
        "new_indexed": new_indexed,
        "remaining": remaining,
        "target": target,
        "total_chunks": total_chunks,
        "rate_per_sec": round(rate, 1),
        "elapsed_min": round(elapsed / 60, 1),
        "eta_min": round(eta_min, 0),
        "eta_hours": round(eta_hours, 1),
        "percent": round(processed / target * 100, 1) if target > 0 else 0,
        "link_lists_mb": round(link_mb, 1),
        "free_disk_gb": round(free_gb, 1),
        "last_update": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        PROGRESS_PATH.write_text(json.dumps(progress, indent=2, ensure_ascii=False))
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="Emsal karar vektör indeksi oluştur")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=200)
    args = parser.parse_args()

    print("=" * 60)
    print("🏛️  UYAP Emsal Karar Vektör İndeksi Oluşturucu")
    print("=" * 60)
    print(f"📁 DB: {DB_PATH}")
    print(f"📦 Chroma: {CHROMA_PATH}")
    print(f"🤖 Model: {EMBEDDING_MODEL}")
    print(f"📏 Chunk: {CHUNK_SIZE} | Overlap: {CHUNK_OVERLAP}")
    if args.limit:
        print(f"🔢 Limit: {args.limit:,}")
    print("=" * 60)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=API_KEY,
        request_timeout=60,
        max_retries=5,
    )
    os.makedirs(CHROMA_PATH, exist_ok=True)
    vectorstore = Chroma(
        collection_name="kararlar",
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH,
        collection_metadata={
            "hnsw:batch_size": 50000,
            "hnsw:sync_threshold": 50000,
            "hnsw:num_threads": 2
        }
    )

    # Resume support: get existing karar IDs
    print("\n📊 Mevcut indeks kontrol ediliyor (sayfalı yükleme)...")
    existing_ids = set()
    limit = 50000
    offset = 0
    while True:
        batch = vectorstore._collection.get(limit=limit, offset=offset, include=[])
        if not batch or not batch.get("ids"):
            break
        existing_ids.update(batch["ids"])
        print(f"  📥 Yüklenen: {len(existing_ids):,} chunk...", end="\r", flush=True)
        if len(batch["ids"]) < limit:
            break
        offset += limit
    
    print(f"\n✅ Mevcut: {len(existing_ids):,} chunk yüklendi.")
    existing_karar_ids = set()
    for eid in existing_ids:
        parts = eid.rsplit("_chunk_", 1)
        if parts:
            existing_karar_ids.add(parts[0])
    print(f"✅ Mevcut: {len(existing_ids):,} chunk ({len(existing_karar_ids):,} karar)")
    
    # Bellek optimizasyonu: existing_ids kümesini temizle
    import gc
    del existing_ids
    gc.collect()

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    
    print("\n🔍 Veritabanındaki geçerli kararlar taranıyor (sadece ID'ler)...")
    all_rows = conn.execute(
        "SELECT id FROM kararlar ORDER BY id"
    ).fetchall()
    
    if args.limit:
        all_rows = all_rows[:args.limit]
        
    total = len(all_rows)
    target = total
    
    todo_ids = []
    skipped = 0
    for r in all_rows:
        karar_id_str = str(r["id"])
        if karar_id_str in existing_karar_ids:
            skipped += 1
        else:
            todo_ids.append(r["id"])
            
    print(f"✅ Tarama tamamlandı. Toplam: {total:,} karardan {skipped:,} adedi atlanacak, {len(todo_ids):,} karar indekslenecek.")
    
    # Bellek optimizasyonunu yapıp all_rows listesini temizle
    del all_rows
    gc.collect()

    print(f"\n🚀 {len(todo_ids):,} yeni kayıt işlenecek (toplam: {total:,})")
    print("-" * 60)

    batch_docs, batch_ids = [], []
    processed = skipped
    total_chunks = 0
    start_time = time.time()

    # SQLite sorgu limitini aşmamak için todo_ids listesini batch'ler halinde sorguluyoruz
    db_batch_size = 1000
    for idx in range(0, len(todo_ids), db_batch_size):
        chunk_ids = todo_ids[idx : idx + db_batch_size]
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = conn.execute(
            f"SELECT id, daire, esas_no, karar_no, karar_tarihi, metin "
            f"FROM kararlar WHERE id IN ({placeholders})",
            chunk_ids
        ).fetchall()
        
        # ID sıralamasını korumak için sıralıyoruz
        rows_dict = {r["id"]: r for r in rows}
        sorted_rows = [rows_dict[rid] for rid in chunk_ids if rid in rows_dict]

        for row in sorted_rows:
            karar_id = str(row["id"])
            text = clean_text(row["metin"])
            if not text:
                processed += 1
                continue

            metadata = {
                "karar_id": karar_id,
                "daire": row["daire"] or "",
                "esas_no": row["esas_no"] or "",
                "karar_no": row["karar_no"] or "",
                "karar_tarihi": row["karar_tarihi"] or "",
            }

            chunks = splitter.split_text(text)
            for i, chunk in enumerate(chunks):
                doc_id = f"{karar_id}_chunk_{i}"
                doc = Document(
                    page_content=chunk,
                    metadata={**metadata, "chunk_index": i, "total_chunks": len(chunks)},
                )
                batch_ids.append(doc_id)
                batch_docs.append(doc)

            processed += 1
            total_chunks += len(chunks)

            if len(batch_docs) >= args.batch_size:
                try:
                    vectorstore.add_documents(batch_docs, ids=batch_ids)
                except Exception as e:
                    print(f"\n❌ Batch hatası: {e}")
                    for si in range(0, len(batch_docs), 50):
                        try:
                            vectorstore.add_documents(
                                batch_docs[si : si + 50], ids=batch_ids[si : si + 50]
                            )
                        except Exception as e2:
                            print(f"   ⚠️ Mini-batch hatası: {e2}")

                # Güvenlik Kontrolleri
                safe, err = check_safeguards(CHROMA_PATH)
                if not safe:
                    write_progress(processed, skipped, total_chunks, target, start_time, status="STOPPED_SAFETY")
                    print(f"\n🚨 [GÜVENLİK FRENİ] İşlem durduruluyor: {err}")
                    sys.exit(1)

                # İlerleme dosyasını güncelle
                write_progress(processed, skipped, total_chunks, target, start_time)

                elapsed = time.time() - start_time
                rate = (processed - skipped) / elapsed if elapsed > 0 else 0
                eta = (target - processed) / rate / 60 if rate > 0 else 0
                print(
                    f"  📈 {processed:>8,}/{target:,} | "
                    f"{total_chunks:>10,} chunk | "
                    f"Atlandı: {skipped:,} | "
                    f"{rate:.1f} kayıt/sn | "
                    f"ETA: {eta:.0f} dk"
                )
                batch_docs, batch_ids = [], []

    if batch_docs:
        try:
            vectorstore.add_documents(batch_docs, ids=batch_ids)
        except Exception as e:
            print(f"\n❌ Son batch hatası: {e}")

    conn.close()
    elapsed = time.time() - start_time

    # Son ilerleme dosyasını yaz
    write_progress(processed, skipped, total_chunks, target, start_time, status="completed")

    print("\n" + "=" * 60)
    print("✅ İndeks oluşturma tamamlandı!")
    print(f"   İşlenen: {processed:,} | Atlanan: {skipped:,}")
    print(f"   Chunk: {total_chunks:,} | Süre: {elapsed / 60:.1f} dk")
    print(f"   Toplam indeks: {vectorstore._collection.count():,} chunk")
    print(f"   📊 İlerleme dosyası: {PROGRESS_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()

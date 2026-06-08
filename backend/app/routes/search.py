from fastapi import APIRouter, HTTPException, Query
from app.db.database import get_karar, search_kararlar, get_daireler, get_db
from app.rag.retriever import search_similar

router = APIRouter(prefix="/api", tags=["search"])


@router.get("/search")
async def search(
    q: str = Query("", description="Arama sorgusu"),
    daire: str = Query("", description="Daire filtresi"),
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
):
    offset = (page - 1) * per_page
    if q and len(q) > 3:
        filter_dict = {"daire": daire} if daire else None
        results = await search_similar(q, k=per_page, filter_dict=filter_dict)
        kararlar = []
        seen = set()
        for doc, score in results:
            kid = doc.metadata.get("karar_id", "")
            if kid not in seen:
                seen.add(kid)
                kararlar.append({
                    "id": kid,
                    "daire": doc.metadata.get("daire", ""),
                    "esas_no": doc.metadata.get("esas_no", ""),
                    "karar_no": doc.metadata.get("karar_no", ""),
                    "karar_tarihi": doc.metadata.get("karar_tarihi", ""),
                    "relevance_score": round(score, 3),
                    "snippet": doc.page_content[:300] + "...",
                })
        return {"results": kararlar, "total": len(kararlar)}
    else:
        results = await search_kararlar(q, daire, per_page, offset)
        return {"results": results, "total": len(results)}


@router.get("/karar/{karar_id}")
async def get_karar_detail(karar_id: str):
    karar = await get_karar(karar_id)
    if not karar:
        raise HTTPException(status_code=404, detail="Karar bulunamadı")
    return karar


@router.get("/daireler")
async def list_daireler():
    return await get_daireler()


@router.get("/stats")
async def get_stats():
    async with get_db() as conn:
        async with conn.execute("SELECT COUNT(*) FROM kararlar") as cursor:
            row = await cursor.fetchone()
            total = row[0]
            
    try:
        from app.rag.retriever import get_vectorstore
        indexed = get_vectorstore()._collection.count()
    except Exception:
        indexed = 0
    return {"total_kararlar": total, "indexed_chunks": indexed}

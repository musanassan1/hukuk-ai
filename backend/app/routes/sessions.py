from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from app.db.database import (
    list_sessions,
    create_session,
    update_session_title,
    delete_session,
    get_session_messages,
    add_message,
)

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


class CreateSessionRequest(BaseModel):
    id: str
    title: str = "Yeni Sohbet"


class UpdateTitleRequest(BaseModel):
    title: str


class AddMessageRequest(BaseModel):
    role: str
    content: str
    sources: Optional[list] = None


@router.get("/")
async def get_sessions():
    """Tüm sohbet oturumlarını listele (Asenkron)."""
    return await list_sessions()


@router.post("/")
async def create_new_session(request: CreateSessionRequest):
    """Yeni sohbet oturumu oluştur (Asenkron)."""
    try:
        return await create_session(request.id, request.title)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{session_id}/messages")
async def get_messages(session_id: str):
    """Bir oturumun mesajlarını getir (Asenkron)."""
    return await get_session_messages(session_id)


@router.post("/{session_id}/messages")
async def post_message(session_id: str, request: AddMessageRequest):
    """Oturuma mesaj ekle (Asenkron)."""
    await add_message(session_id, request.role, request.content, request.sources)
    return {"status": "ok"}


@router.patch("/{session_id}")
async def patch_session(session_id: str, request: UpdateTitleRequest):
    """Oturum başlığını güncelle (Asenkron)."""
    await update_session_title(session_id, request.title)
    return {"status": "ok"}


@router.delete("/{session_id}")
async def remove_session(session_id: str):
    """Oturumu sil (Asenkron)."""
    await delete_session(session_id)
    return {"status": "ok"}

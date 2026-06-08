from pydantic import BaseModel
from typing import Optional


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []
    filter_daire: Optional[str] = None
    filter_year_from: Optional[int] = None
    filter_year_to: Optional[int] = None

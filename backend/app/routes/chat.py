import json
from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse
from app.models import ChatRequest
from app.rag.chain import chat_stream

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("/")
async def chat_endpoint(request: ChatRequest):
    try:
        history = [{"role": m.role, "content": m.content} for m in request.history]
        filter_dict = {}
        if request.filter_daire:
            filter_dict["daire"] = request.filter_daire
        if request.filter_year_from:
            filter_dict["year_from"] = request.filter_year_from
        if request.filter_year_to:
            filter_dict["year_to"] = request.filter_year_to
        filter_dict = filter_dict or None
        generator, sources, highlight_terms = await chat_stream(request.message, history, filter_dict)

        async def event_generator():
            yield {"event": "sources", "data": json.dumps(sources, ensure_ascii=False)}
            if highlight_terms:
                yield {"event": "highlight", "data": json.dumps(highlight_terms, ensure_ascii=False)}
            async for chunk in generator:
                if chunk:
                    yield {"event": "message", "data": json.dumps({"content": chunk}, ensure_ascii=False)}
            yield {"event": "done", "data": json.dumps({"status": "complete"})}

        return EventSourceResponse(event_generator())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

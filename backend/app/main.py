from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import chat, search, sessions
from app.logging_config import setup_logging
from app.middleware import RequestLoggingMiddleware

# Initialize structured logging
setup_logging()

app = FastAPI(
    title="Hukuk AI - Emsal Karar Sohbet Botu",
    description="UYAP Emsal Karar veritabanı üzerinden RAG tabanlı hukuki asistan",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(RequestLoggingMiddleware)

app.include_router(chat.router)
app.include_router(search.router)
app.include_router(sessions.router)


@app.get("/")
async def root():
    return {"message": "Hukuk AI API çalışıyor", "version": "1.0.0"}


@app.get("/health")
async def health():
    return {"status": "ok"}

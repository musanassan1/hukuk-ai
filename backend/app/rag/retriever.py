import asyncio
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from app.config import settings

_vectorstore = None


def get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
        )
        _vectorstore = Chroma(
            collection_name="kararlar",
            embedding_function=embeddings,
            persist_directory=settings.chroma_db_path,
            collection_metadata={
                "hnsw:batch_size": 50000,
                "hnsw:sync_threshold": 50000,
                "hnsw:num_threads": 2
            }
        )
    return _vectorstore


async def search_similar(query: str, k: int = None, filter_dict: dict = None) -> list:
    """Vektör benzerliği ile arama yap (Asenkron).
    ChromaDB'nin ağır matematiksel benzerlik hesaplamaları sırasında 
    FastAPI ana olay döngüsünü tıkamamak için asyncio.to_thread kullanır.
    """
    k = k or settings.top_k
    vs = get_vectorstore()
    search_kwargs = {"k": k}
    if filter_dict:
        search_kwargs["filter"] = filter_dict
        
    return await asyncio.to_thread(
        vs.similarity_search_with_relevance_scores,
        query,
        **search_kwargs
    )

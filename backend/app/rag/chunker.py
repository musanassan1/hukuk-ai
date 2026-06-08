import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def clean_text(text: str) -> str:
    """Hukuki metin temizleme ve standartlaştırma."""
    if not text:
        return ""
    
    # Tabları boşluğa çevir
    text = text.replace("\t", " ")
    
    # Cedilla karakterini sil (Elektronik imza veya tik ikonundan kalan OCR bozukluğu)
    text = text.replace("¸", "")
    
    # 4 veya daha fazla noktayı (anonimleştirme) 3 noktaya indir
    text = re.sub(r"\.{4,}", "...", text)
    
    # Mahkeme heyeti şablonlarını temizle (BAŞKAN, ÜYE, KATİP, HAKİM)
    text = re.sub(r"(?im)^(?:BAŞKAN|ÜYE|KATİP|HAKİM|BAŞKAN V\.|ÜYE V\.)\s*:.*?(?:\n|$)", "", text)
    
    # 3'ten fazla art arda gelen yeni satırları çift yeni satıra indir
    text = re.sub(r"\n{3,}", "\n\n", text)
    
    # 2'den fazla yan yana boşluğu teke indir
    text = re.sub(r" {2,}", " ", text)
    
    return text.strip()


def create_chunks(
    text: str,
    metadata: dict,
    chunk_size: int = 2500,
    chunk_overlap: int = 400,
) -> list[tuple[str, Document]]:
    """Metni chunk'lara böl ve Document nesneleri döndür."""
    text = clean_text(text)
    if not text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_text(text)
    results = []
    for i, chunk in enumerate(chunks):
        doc_id = f"{metadata['karar_id']}_chunk_{i}"
        doc_metadata = {**metadata, "chunk_index": i, "total_chunks": len(chunks)}
        results.append((doc_id, Document(page_content=chunk, metadata=doc_metadata)))
    return results

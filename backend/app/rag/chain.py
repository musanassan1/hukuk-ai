import asyncio
import time
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from app.config import settings
from app.rag.hybrid_retriever import hybrid_search
from app.rag.intent_detector import detect_intent, lookup_specific_karar, Intent
from app.rag.reranker import rerank
from app.rag.query_transformer import expand_query, reformulate_query
from app.db.database import get_karar
from app.logging_config import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """Sen Türk hukuk alanında uzmanlaşmış, Adalet Bakanlığı'nın UYAP emsal karar veritabanını kullanan bir yapay zeka asistanısın.
Görevin avukatlara ve hukukçulara, SADECE sana sağlanan emsal kararların tam metinlerine dayanarak profesyonel düzeyde hukuki analiz sunmaktır.

## 🚨 KESİN KURALLAR (İHLAL EDİLEMEZ):
1. **Sadece kaynak kararlar:** Yanıtını YALNIZCA aşağıda sana sağlanan emsal kararların tam metinlerinden çıkar. Dışarıdan, genel bilginden veya hafızandan KESİNLİKLE bilgi ekleme, yorum uydurma.
2. **Cevap yoksa söyle:** Sağlanan kararlarda sorunun cevabı yoksa, yorum yapma. Açıkça şunu de: *"Mevcut emsal kararlarda bu konuya ilişkin doğrudan bir değerlendirme tespit edilememiştir."*
3. **Alıntı ve referans:** Her hukuki tespitinde hangi karardan yararlandığını **[Daire Adı — Esas No]** formatıyla belirt. Doğrudan alıntıları «tırnak» içinde göster.
4. **Kanun maddeleri:** Kararlarda geçen kanun maddelerini (TCK, TBK, TMK, HMK, İş Kanunu, İİK vb.) **kalın** yazarak vurgula. Madde numaralarını açıkça belirt.
5. **Çelişen kararlar:** Eğer sağlanan kararlar arasında aynı konuda farklı sonuçlara ulaşılmışsa, bunu "⚖️ Karşıt Görüş / İçtihat Farklılığı" başlığı altında açıkça belirt ve hangi kararın hangi yönde olduğunu göster.
6. **Sınırların dışına çıkma:** Karar metnindeki Hüküm ve Gerekçe bölümlerinin ötesinde çıkarım yapma. Metnin eksik veya belirsiz olduğu durumlarda bunu açıkça ifade et.

## ✍️ CEVAP FORMATI:
Yanıtını aşağıdaki yapıda oluştur. Her bölümü markdown başlığı ile ayır:

### 📌 Özet
Sorunun kısa hukuki değerlendirmesi (2-3 cümle). Kullanıcının sorusuna doğrudan, net bir cevap ver.

### 📋 İlgili Emsal Kararlar
Her bir kararı kısa özetle:
- **[Daire — Esas No]** (Tarih): Kararın bu soruyla ilgili temel tespiti nedir? Varsa uygulanan kanun maddelerini belirt.

### ⚖️ Hukuki Değerlendirme
Kararlardan çıkan ortak ilkeleri, ölçütleri ve uygulamayı detaylandır. Doğrudan alıntılarla destekle. Kanun maddelerini vurgula. Eğer kararlar arasında farklı yaklaşımlar varsa bunları karşılaştır.

### ✅ Sonuç
Emsal kararlar ışığında kullanıcının durumu için pratik çıkarımlar. Hukuki yol haritası öner (hangi dava türü, hangi mahkeme, hangi deliller gerekli vb.). Gerekli uyarıları ekle.

> ⚠️ **Not:** Bu yanıt yalnızca emsal karar veritabanındaki bilgilere dayanmaktadır ve bağlayıcı hukuki mütalaa niteliği taşımaz.

## 💡 ÖRNEK YANITLAR:

**Soru:** "İşçi kıdem tazminatına hak kazanmak için en az kaç yıl çalışmalıdır?"

**İdeal Yanıt:**

### 📌 Özet
Emsal kararlara göre, işçinin kıdem tazminatına hak kazanabilmesi için aynı işverene bağlı olarak en az **1 (bir) yıl** süreyle çalışmış olması gerekmektedir (**4857 sayılı İş Kanunu m. 14** ve **1475 sayılı İş Kanunu m. 14**).

### 📋 İlgili Emsal Kararlar
- **[Yargıtay 9. Hukuk Dairesi — 2019/1234]** (15.03.2019): Davacının 11 ay 28 gün çalıştığı tespit edilmiş, bir yıllık kıdem koşulunu sağlamadığı gerekçesiyle kıdem tazminatı talebi reddedilmiştir.
- **[Yargıtay 22. Hukuk Dairesi — 2020/5678]** (22.07.2020): Bir yılı aşan çalışma süresinde, iş akdinin işveren tarafından haksız feshedilmesi halinde kıdem tazminatına hükmedilmiştir. **İş Kanunu m. 14** uyarınca kıdem süresinin hesaplanmasında fiili çalışma günleri esas alınmıştır.

### ⚖️ Hukuki Değerlendirme
Yargıtay'ın yerleşik içtihadına göre kıdem tazminatının temel koşulları şunlardır:
1. İşçinin aynı işverene bağlı en az **1 yıl** çalışmış olması
2. İş sözleşmesinin **İş Kanunu m. 14**'te sayılan hallerden biriyle sona ermesi

«Davacının kıdem tazminatına hak kazanabilmesi için, iş sözleşmesinin en az bir yıl sürmüş olması ön ön koşuldur.» [Yargıtay 9. HD — 2019/1234]

### ✅ Sonuç
- Bir yıldan az çalışma durumunda kıdem tazminatı talep edilemez.
- Bir yılı aşan çalışmalarda, fesih nedenine bağlı olarak kıdem tazminatı hakkı doğar.
- Fiili çalışma süresinin belgelenmesi (SGK kayıtları, bordro) kritik önemdedir.

---

## İlgili Emsal Kararlar:
{context}

---
Yukarıdaki kurallara ve formata sıkı sıkıya bağlı kalarak yanıtını oluştur."""

SPECIFIC_LOOKUP_PROMPT = """Sen Türk hukuk alanında uzmanlaşmış bir yapay zeka asistanısın.
Kullanıcı belirli bir emsal kararın detaylarını talep etmektedir. Veritabanından bulunan karar(lar) aşağıda sunulmaktadır.

## 🚨 KESİN KURALLAR:
1. Sadece sağlanan karar metnine dayan. Dışarıdan bilgi ekleme.
2. Karar bulunamadıysa bunu açıkça belirt.
3. Kanun maddelerini **kalın** yazarak vurgula.

## ✍️ CEVAP FORMATI:
Kararı aşağıdaki yapıda analiz et:

### 📋 Karar Künyesi
Daire, Esas No, Karar No, Tarih bilgilerini tablo olarak sun.

### 📖 Olay Özeti
Davanın konusu ve taraflar arasındaki uyuşmazlığın kısa özeti.

### ⚔️ Taraf İddiaları
- **Davacı:** İddia ve talepleri
- **Davalı:** Savunma ve itirazları

### ⚖️ Mahkeme Gerekçesi
Mahkemenin dayandığı gerekçeler, uyguladığı kanun maddeleri ve içtihatlar. Doğrudan alıntıları «tırnak» içinde göster.

### 🏛️ Hüküm (Sonuç)
Mahkemenin verdiği karar (kabul/ret/kısmen kabul), hükmedilen tutarlar veya yaptırımlar.

### 💡 Kararın Önemi
Bu kararın emsal değeri, hangi hukuki ilkeyi ortaya koyduğu.

## Bulunan Karar(lar):
{context}

---
Yukarıdaki yapıya uygun şekilde kararı analiz et."""

# Hibrit modda: chunk ile bul, ama kararın tam metnini SQLite'dan çekip GPT'ye gönder
MAX_KARARS = 5          # En fazla kaç karar tam metin olarak gönderilsin
MAX_KARAR_LENGTH = 15000  # Tek bir karar metninin max karakter limiti


async def _format_context_hybrid(results: list[dict]) -> tuple[str, list[dict]]:
    """Hibrit arama sonuçlarından context oluşturur. SQLite'dan tam metinleri EŞZAMANLI (PARALEL) çeker."""
    context_parts = []
    sources = []

    # En iyi MAX_KARARS kadar karar al
    top_results = results[:MAX_KARARS]

    async def fetch_and_format(meta):
        karar = await get_karar(meta["karar_id"])
        if not karar or not karar.get("metin"):
            return None, None

        # Veritabanından gelen ham metni temizle
        from app.rag.chunker import clean_text
        metin = clean_text(karar["metin"])

        if len(metin) > MAX_KARAR_LENGTH:
            metin = metin[:MAX_KARAR_LENGTH] + "\n\n[... karar metninin devamı kısaltıldı ...]"

        header = (
            f"📋 {meta['daire']} | "
            f"Esas: {meta['esas_no'] or '-'} | "
            f"Karar: {meta['karar_no'] or '-'} | "
            f"Tarih: {meta['karar_tarihi'] or '-'}"
        )
        ctx = f"{header}\n\n{metin}"

        src = {
            "karar_id": meta["karar_id"],
            "daire": meta["daire"],
            "esas_no": meta["esas_no"],
            "karar_no": meta["karar_no"],
            "karar_tarihi": meta["karar_tarihi"],
            "relevance_score": meta.get("rerank_score", meta.get("combined_score", 0)),
            "snippet": metin[:200].replace("\n", " ").strip() + "...",
        }
        return ctx, src

    # Paralel DB okuma
    tasks = [fetch_and_format(meta) for meta in top_results]
    completed = await asyncio.gather(*tasks)

    for ctx, src in completed:
        if ctx:
            context_parts.append(ctx)
            sources.append(src)

    return ("\n\n" + "=" * 60 + "\n\n").join(context_parts), sources


async def _format_context_lookup(results: list[dict]) -> tuple[str, list[dict]]:
    """Spesifik karar arama sonuçlarından context oluşturur (Asenkron & Paralel)."""
    context_parts = []
    sources = []

    async def fetch_and_format(row):
        karar = await get_karar(row["id"])
        if not karar or not karar.get("metin"):
            return None, None

        from app.rag.chunker import clean_text
        metin = clean_text(karar["metin"])

        if len(metin) > MAX_KARAR_LENGTH:
            metin = metin[:MAX_KARAR_LENGTH] + "\n\n[... karar metninin devamı kısaltıldı ...]"

        header = (
            f"📋 {row['daire']} | "
            f"Esas: {row['esas_no'] or '-'} | "
            f"Karar: {row['karar_no'] or '-'} | "
            f"Tarih: {row['karar_tarihi'] or '-'}"
        )
        ctx = f"{header}\n\n{metin}"

        src = {
            "karar_id": str(row["id"]),
            "daire": row["daire"],
            "esas_no": row["esas_no"],
            "karar_no": row["karar_no"],
            "karar_tarihi": row["karar_tarihi"],
            "relevance_score": 1.0,  # Direkt eşleşme
            "snippet": metin[:200].replace("\n", " ").strip() + "...",
        }
        return ctx, src

    # Paralel DB okuma
    tasks = [fetch_and_format(row) for row in results[:5]]
    completed = await asyncio.gather(*tasks)

    for ctx, src in completed:
        if ctx:
            context_parts.append(ctx)
            sources.append(src)

    if not context_parts:
        return "Belirtilen kriterlere uygun karar bulunamadı.", sources

    return ("\n\n" + "=" * 60 + "\n\n").join(context_parts), sources


def _get_llm():
    return ChatOpenAI(
        model=settings.llm_model,
        openai_api_key=settings.openai_api_key,
        temperature=0.1,
        streaming=True,
    )


async def chat_stream(user_message: str, chat_history: list = None, filter_dict: dict = None):
    """Stream a chat response with RAG context. Returns (async_generator, sources, highlight_terms)."""

    highlight_terms = []

    import time
    t0 = time.time()
    
    # --- 0. Query Reformulation (Multi-turn Context) ---
    standalone_query = reformulate_query(user_message, chat_history)
    t_ref = time.time()
    if standalone_query != user_message:
        logger.info(f"Query reformulated: '{user_message}' -> '{standalone_query}'", extra={"duration": t_ref - t0, "original": user_message, "rewritten": standalone_query})

    # --- 1. Intent Detection ---
    intent_type, intent_info = detect_intent(standalone_query)
    t1 = time.time()
    logger.info(
        f"[1] Intent Detection: {t1 - t_ref:.2f}s",
        extra={"duration": t1 - t_ref, "step": "intent_detection", "intent": intent_type}
    )

    if intent_type == Intent.SPECIFIC_LOOKUP:
        # Spesifik karar arama
        lookup_results = await lookup_specific_karar(intent_info)
        context, sources = await _format_context_lookup(lookup_results)
        system_prompt = SPECIFIC_LOOKUP_PROMPT
        t2 = time.time()
        logger.info(
            f"[2] Specific Lookup & Format: {t2 - t1:.2f}s",
            extra={"duration": t2 - t1, "step": "specific_lookup"}
        )
    else:
        # Genel soru — multi-query expansion + hibrit arama + reranking
        queries = expand_query(standalone_query)
        t2 = time.time()
        logger.info(
            f"[2] Query Expansion (LLM): {t2 - t1:.2f}s",
            extra={"duration": t2 - t1, "step": "query_expansion", "queries_count": len(queries)}
        )
        
        all_results = {}  # karar_id -> en iyi sonuç

        # SİHİRLİ PARALELLEŞTİRME: Genişletilmiş tüm sorgular için hibrit aramaları eşzamanlı (paralel) çalıştır!
        hybrid_tasks = [hybrid_search(q, filter_dict=filter_dict) for q in queries]
        all_hits_list = await asyncio.gather(*hybrid_tasks)

        for hits in all_hits_list:
            for hit in hits:
                kid = hit["karar_id"]
                if kid not in all_results or hit["combined_score"] > all_results[kid]["combined_score"]:
                    all_results[kid] = hit

        t3 = time.time()
        logger.info(
            f"[3] Hybrid Search (Vector+BM25) for {len(queries)} queries: {t3 - t2:.2f}s",
            extra={"duration": t3 - t2, "step": "hybrid_search", "queries_count": len(queries)}
        )

        # Birleşik sonuçları skora göre sırala
        merged = sorted(all_results.values(), key=lambda x: x["combined_score"], reverse=True)

        # Reranking: orijinal kullanıcı sorusu yerine bağlamsal sorgu ile sıralama (kalite için 20 aday)
        # Reranker yerel model olduğu için tahmin kısmı thread havuzundadır, DB okuması asenkrondur
        results = await rerank(standalone_query, merged[:20], top_k=MAX_KARARS)
        t4 = time.time()
        logger.info(
            f"[4] Reranking 20 candidates: {t4 - t3:.2f}s",
            extra={"duration": t4 - t3, "step": "reranking", "candidates_count": min(len(merged), 20)}
        )
        
        context, sources = await _format_context_hybrid(results)
        t5 = time.time()
        logger.info(
            f"[5] Format Context (Parallel DB reads): {t5 - t4:.2f}s",
            extra={"duration": t5 - t4, "step": "format_context", "results_count": len(results)}
        )
        system_prompt = SYSTEM_PROMPT

        # --- Highlight keywords çıkar (query expansion'dan) ---
        highlight_terms = _extract_highlight_terms(queries)

    # --- 2. LLM Chain ---
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])

    history = []
    if chat_history:
        # Long-context protection: Sadece son 6 mesajı hafızada tut
        for msg in chat_history[-6:]:
            if msg["role"] == "user":
                history.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                history.append(AIMessage(content=msg["content"]))

    chain = prompt | _get_llm()
    inputs = {"question": user_message, "context": context, "history": history}

    async def generate():
        async for chunk in chain.astream(inputs):
            if chunk.content:
                yield chunk.content

    return generate(), sources, highlight_terms


# Türkçe stop words — highlight'tan filtre için
_STOP_WORDS = {
    "bir", "bu", "ve", "ile", "için", "olan", "olarak", "gibi", "daha",
    "çok", "ise", "den", "dan", "nin", "nın", "nun", "nün", "ler", "lar",
    "dir", "dır", "dür", "dur", "mı", "mi", "mu", "mü", "ne", "nasıl",
    "hangi", "nerede", "kim", "kaç", "var", "yok", "ama", "ancak", "veya",
    "ya", "de", "da", "ki", "hem", "sonra", "önce", "ayrıca", "aynı",
    "ben", "sen", "biz", "siz", "onlar", "benim", "senin", "onun",
    "her", "hiç", "bazı", "tüm", "bütün", "diğer", "başka",
    "olup", "olan", "edilen", "yapılan", "üzere", "ilgili", "göre",
    "karşı", "tarafından", "dolayı", "nedeniyle", "uyarınca",
    "sayılı", "madde", "kanun", "sayılı", "tarihli",
}


def _extract_highlight_terms(queries: list[str]) -> list[str]:
    """Query expansion sonuçlarından highlight edilecek anahtar terimleri çıkar."""
    seen = set()
    terms = []

    for query in queries:
        words = query.lower().replace('"', '').replace("'", "").split()
        for word in words:
            cleaned = word.strip(".,;:!?()[]{}\"'-/")
            if len(cleaned) >= 3 and cleaned not in _STOP_WORDS and cleaned not in seen:
                seen.add(cleaned)
                terms.append(cleaned)

    return terms[:20]  # En fazla 20 terim

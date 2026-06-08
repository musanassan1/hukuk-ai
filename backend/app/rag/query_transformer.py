"""Query Transformation: Kullanıcının sorusunu hukuki arama sorguları haline dönüştürür.

Kullanıcı doğal dilde soruyor → GPT bu soruyu 3 farklı arama sorgusuna çeviriyor →
her sorguyla ayrı ayrı arama yapılıp sonuçlar birleştiriliyor.

Örnek:
  Girdi:  "Kiracım 3 aydır kira ödemiyor, tahliye edebilir miyim?"
  Çıktı:  [
    "kira bedelinin ödenmemesi nedeniyle tahliye davası",
    "kiracının temerrüdü TBK 315 ihtarname süresi",
    "kira alacağı icra takibi tahliye"
  ]
"""
from openai import OpenAI
from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

_client = None

EXPANSION_PROMPT = """Sen bir Türk hukuk arama motoru asistanısın.
Kullanıcının aşağıdaki mesajını analiz et ve bir emsal karar veritabanında arama yapmak için
3 farklı arama sorgusuna dönüştür.

Kurallar:
- Kullanıcı bir hikaye veya olay anlatıyorsa, olaydan HER BİR hukuki meseleyi ayrı ayrı tespit et.
  Örneğin "patronum beni kovdu ve fazla mesai ödemedi" → haksız fesih ayrı sorgu, fazla mesai alacağı ayrı sorgu.
- Her sorgu farklı bir hukuki meseleye veya farklı hukuki terminolojiye odaklansın.
- Günlük dili hukuki dile çevir (örn: "patronum kovdu" → "iş akdinin haksız feshi", "kaza yaptım" → "haksız fiil tazminat sorumluluğu").
- Mümkünse ilgili kanun isimlerini ekle (İş Kanunu, TBK, TCK, TMK, HMK vb.) ama uydurma.
- Her sorguyu yeni satıra yaz, başka hiçbir şey yazma. Numara, tire, açıklama ekleme.
- Tam olarak 3 satır yaz.

Kullanıcının mesajı:
{question}"""


REFORMULATION_PROMPT = """Sana bir sohbet geçmişi ve kullanıcının son sorusu verilecek.
Eğer kullanıcının son sorusu geçmişteki konuşmalara atıfta bulunuyorsa (takip sorusu ise), bu soruyu geçmiş bağlamını içerecek şekilde kendi başına anlaşılır, net bir Türkçe hukuki arama sorgusu olarak yeniden yaz.
Eğer son soru zaten kendi başına net ve anlaşılırsa veya geçmişe atıfta bulunmuyorsa, hiçbir değişiklik yapmadan orijinal soruyu aynen döndür.

Kurallar:
- Sadece yeniden yazılmış sorguyu döndür, başka hiçbir açıklama veya ek bilgi yazma.
- Hukuki terminolojiyi koru.

Sohbet Geçmişi:
{chat_history}

Kullanıcının Son Sorusu:
{question}

Standalone Sorgu:"""


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


def reformulate_query(user_message: str, chat_history: list[dict]) -> str:
    """Sohbet geçmişini kullanarak takip sorusunu bağımsız bir sorguya dönüştür."""
    if not chat_history:
        return user_message

    try:
        # Sohbet geçmişini metne dönüştür
        history_text = ""
        for msg in chat_history[-5:]:  # Sadece son 5 mesajı al (bağlam için yeterli)
            role = "Kullanıcı" if msg["role"] == "user" else "Asistan"
            history_text += f"{role}: {msg['content']}\n"

        client = _get_client()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "user", "content": REFORMULATION_PROMPT.format(chat_history=history_text, question=user_message)}
            ],
            temperature=0.0,
            max_tokens=150,
        )
        rewritten = response.choices[0].message.content.strip()
        if rewritten:
            logger.info(f"Sorgu yeniden yazıldı: '{user_message}' -> '{rewritten}'", extra={"original": user_message, "rewritten": rewritten})
            return rewritten
    except Exception as e:
        logger.error(f"Sorgu yeniden yazma hatası: {e}", exc_info=True)
        
    return user_message


def expand_query(user_question: str) -> list[str]:
    """Kullanıcı sorusundan 3 farklı arama sorgusu üret.

    Args:
        user_question: Kullanıcının orijinal sorusu

    Returns:
        list[str]: 3 arama sorgusu + orijinal soru = toplam 4 sorgu
    """
    try:
        client = _get_client()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "user", "content": EXPANSION_PROMPT.format(question=user_question)}
            ],
            temperature=0.3,
            max_tokens=200,
        )

        raw = response.choices[0].message.content.strip()
        # Her satırı bir sorgu olarak al
        queries = [line.strip() for line in raw.split("\n") if line.strip()]
        # Fazla satır geldiyse ilk 3'ü al
        queries = queries[:3]

    except Exception as e:
        logger.error(f"Query expansion hatası: {e}", exc_info=True)
        queries = []

    # Orijinal soruyu da ekle — bazen en iyi sonuç orijinal sorgudan gelir
    all_queries = [user_question] + queries

    return all_queries

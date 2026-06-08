"use client";

import { useState, useRef, useEffect, useCallback, FormEvent } from "react";
import ReactMarkdown from "react-markdown";

/* ---------- types ---------- */
interface ChatMsg {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
}

interface Source {
  karar_id: string;
  daire: string;
  esas_no: string;
  karar_no: string;
  karar_tarihi: string;
  relevance_score: number;
  snippet?: string;
}

interface ChatSession {
  id: string;
  title: string;
  messages: ChatMsg[];
}

interface KararDetail {
  id: number;
  daire: string;
  esas_no: string;
  karar_no: string;
  karar_tarihi: string;
  durum: string;
  metin: string;
}

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const STORAGE_KEY = "hukuk-ai-sessions";

const SUGGESTIONS = [
  {
    title: "İtirazın İptali",
    desc: "İtirazın iptali davasında ispat yükü kime aittir?",
  },
  {
    title: "Kira Uyuşmazlıkları",
    desc: "Kira bedelinin tespiti davalarında emsal kararlar nelerdir?",
  },
  {
    title: "İş Hukuku",
    desc: "İşçinin haklı nedenle fesih halleri nelerdir?",
  },
  {
    title: "Tazminat Davaları",
    desc: "Manevi tazminat miktarı nasıl belirlenir?",
  },
];

/* ===== HIGHLIGHT HELPER ===== */
function highlightText(text: string, terms: string[]): React.ReactNode {
  if (!text || terms.length === 0) return text || "\u00A0";
  // Escape regex special chars and build pattern
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const pattern = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = text.split(pattern);
  if (parts.length === 1) return text;
  return parts.map((part, i) =>
    pattern.test(part) ? (
      <mark key={i} className="highlight-term">
        {part}
      </mark>
    ) : (
      part
    )
  );
}

/* ======================================================== */
export default function Home() {
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [streaming, setStreaming] = useState("");
  const [activeSources, setActiveSources] = useState<Source[]>([]);
  const [showPanel, setShowPanel] = useState(true);
  const [showMobileSidebar, setShowMobileSidebar] = useState(false);
  const [stats, setStats] = useState({ total_kararlar: 0, indexed_chunks: 0 });

  /* daire filter */
  const [daireler, setDaireler] = useState<string[]>([]);
  const [selectedDaire, setSelectedDaire] = useState("");
  const [showDaireFilter, setShowDaireFilter] = useState(false);

  /* year filter */
  const [yearFrom, setYearFrom] = useState("");
  const [yearTo, setYearTo] = useState("");
  const YEARS = Array.from({ length: 2026 - 2018 + 1 }, (_, i) => 2026 - i);

  /* karar detail modal */
  const [modalIndex, setModalIndex] = useState(0);
  const [kararDetail, setKararDetail] = useState<KararDetail | null>(null);
  const [loadingKarar, setLoadingKarar] = useState(false);
  const [copied, setCopied] = useState(false);

  /* highlight terms from query expansion */
  const [highlightTerms, setHighlightTerms] = useState<string[]>([]);

  /* track if initial load from localStorage is done */
  const [initialized, setInitialized] = useState(false);

  const chatEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const active = sessions.find((s) => s.id === activeId) ?? null;

  /* ===== LOAD SESSIONS: Backend'den yükle, yoksa localStorage fallback ===== */
  useEffect(() => {
    (async () => {
      try {
        const res = await fetch(`${API}/api/sessions/`);
        if (res.ok) {
          const serverSessions = await res.json();
          if (serverSessions.length > 0) {
            // Backend'den oturumları ve mesajlarını yükle
            const loaded: ChatSession[] = [];
            for (const s of serverSessions) {
              const msgRes = await fetch(`${API}/api/sessions/${s.id}/messages`);
              const messages = msgRes.ok ? await msgRes.json() : [];
              loaded.push({ id: s.id, title: s.title, messages });
            }
            setSessions(loaded);
            setActiveId(loaded[0]?.id || null);
            setInitialized(true);
            return;
          }
        }
      } catch {}
      // Fallback: localStorage
      try {
        const saved = localStorage.getItem(STORAGE_KEY);
        if (saved) {
          const parsed = JSON.parse(saved);
          if (parsed.sessions?.length) {
            setSessions(parsed.sessions);
            setActiveId(parsed.activeId || null);
          }
        }
      } catch {}
      setInitialized(true);
    })();
  }, []);

  /* ===== localStorage fallback: SAVE on change ===== */
  useEffect(() => {
    if (!initialized) return;
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ sessions, activeId })
      );
    } catch {}
  }, [sessions, activeId, initialized]);

  /* fetch stats */
  useEffect(() => {
    fetch(`${API}/api/stats`)
      .then((r) => r.json())
      .then(setStats)
      .catch(() => {});
  }, []);

  /* fetch daireler */
  useEffect(() => {
    fetch(`${API}/api/daireler`)
      .then((r) => r.json())
      .then(setDaireler)
      .catch(() => {});
  }, []);

  /* auto-scroll */
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [active?.messages.length, streaming]);

  /* auto-resize textarea */
  useEffect(() => {
    const ta = textareaRef.current;
    if (ta) {
      ta.style.height = "auto";
      ta.style.height = Math.min(ta.scrollHeight, 150) + "px";
    }
  }, [input]);

  /* new chat */
  const newChat = useCallback(() => {
    const id = crypto.randomUUID();
    setSessions((p) => [{ id, title: "Yeni Sohbet", messages: [] }, ...p]);
    setActiveId(id);
    setActiveSources([]);
  }, []);

  /* delete chat */
  const deleteChat = useCallback(
    (e: React.MouseEvent, chatId: string) => {
      e.stopPropagation();
      setSessions((p) => p.filter((s) => s.id !== chatId));
      if (activeId === chatId) {
        setActiveId(null);
        setActiveSources([]);
      }
      // Backend'den sil
      fetch(`${API}/api/sessions/${chatId}`, { method: "DELETE" }).catch(() => {});
    },
    [activeId]
  );

  /* open karar detail modal */
  const openKararDetail = useCallback(async (kararId: string, index?: number) => {
    setLoadingKarar(true);
    setKararDetail(null);
    if (index !== undefined) setModalIndex(index);
    try {
      const res = await fetch(`${API}/api/karar/${kararId}`);
      if (!res.ok) throw new Error("Karar bulunamadı");
      const data = await res.json();
      setKararDetail(data);
    } catch (err) {
      console.error(err);
      setKararDetail(null);
      alert("Karar detayı yüklenemedi.");
    } finally {
      setLoadingKarar(false);
    }
  }, []);

  /* navigate between source kararlar in modal */
  const navigateModal = useCallback((direction: -1 | 1) => {
    const newIndex = modalIndex + direction;
    if (newIndex >= 0 && newIndex < activeSources.length) {
      openKararDetail(activeSources[newIndex].karar_id, newIndex);
    }
  }, [modalIndex, activeSources, openKararDetail]);

  /* copy decision metin to clipboard */
  const copyToClipboard = useCallback(() => {
    if (!kararDetail?.metin) return;
    navigator.clipboard.writeText(
      `T.C.\n${kararDetail.daire || ""}\nEsas No: ${kararDetail.esas_no || ""}\nKarar No: ${kararDetail.karar_no || ""}\nKarar Tarihi: ${kararDetail.karar_tarihi || ""}\n\n${kararDetail.metin}`
    );
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }, [kararDetail]);

  /* print decision */
  const printDecision = useCallback(() => {
    window.print();
  }, []);

  /* send message */
  const send = useCallback(
    async (text?: string) => {
      const msg = (text ?? input).trim();
      if (!msg || loading) return;
      setInput("");

      let sid = activeId;
      let isNewSession = false;
      if (!sid) {
        sid = crypto.randomUUID();
        isNewSession = true;
        setSessions((p) => [{ id: sid!, title: msg.slice(0, 40), messages: [] }, ...p]);
        setActiveId(sid);
        // Backend'e yeni oturum kaydet
        fetch(`${API}/api/sessions/`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id: sid, title: msg.slice(0, 40) }),
        }).catch(() => {});
      }

      const userMsg: ChatMsg = { role: "user", content: msg };
      setSessions((p) =>
        p.map((s) => {
          if (s.id !== sid) return s;
          const updated = { ...s, messages: [...s.messages, userMsg] };
          if (s.messages.length === 0) updated.title = msg.slice(0, 40);
          return updated;
        })
      );

      setLoading(true);
      setStreaming("");

      try {
        const current = sessions.find((s) => s.id === sid);
        const history = (current?.messages ?? []).map((m) => ({
          role: m.role,
          content: m.content,
        }));

        const res = await fetch(`${API}/api/chat/`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: msg,
            history,
            filter_daire: selectedDaire || undefined,
            filter_year_from: yearFrom ? Number(yearFrom) : undefined,
            filter_year_to: yearTo ? Number(yearTo) : undefined,
          }),
        });

        const reader = res.body?.getReader();
        if (!reader) throw new Error("No reader");

        const decoder = new TextDecoder();
        let full = "";
        let sources: Source[] = [];
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const lines = buffer.split("\n");
          buffer = lines.pop() ?? "";

          for (const line of lines) {
            if (line.startsWith("event: sources")) {
              const next = lines[lines.indexOf(line) + 1];
              if (next?.startsWith("data: ")) {
                try {
                  sources = JSON.parse(next.slice(6));
                  setActiveSources(sources);
                  setShowPanel(true);
                } catch {}
              }
            } else if (line.startsWith("event: highlight")) {
              const next = lines[lines.indexOf(line) + 1];
              if (next?.startsWith("data: ")) {
                try {
                  const terms = JSON.parse(next.slice(6));
                  setHighlightTerms(terms);
                } catch {}
              }
            } else if (line.startsWith("data: ") && !line.includes('"status"')) {
              try {
                const data = JSON.parse(line.slice(6));
                if (data.content) {
                  full += data.content;
                  setStreaming(full);
                }
              } catch {}
            }
          }
        }

        const assistantMsg: ChatMsg = {
          role: "assistant",
          content: full,
          sources,
        };

        setSessions((p) =>
          p.map((s) =>
            s.id === sid ? { ...s, messages: [...s.messages, assistantMsg] } : s
          )
        );
        setStreaming("");

        // Backend'e mesajları kaydet
        const saveSid = sid!;
        fetch(`${API}/api/sessions/${saveSid}/messages`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ role: "user", content: msg }),
        }).catch(() => {});
        fetch(`${API}/api/sessions/${saveSid}/messages`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ role: "assistant", content: full, sources }),
        }).catch(() => {});
      } catch (err) {
        console.error(err);
        const errorMsg: ChatMsg = {
          role: "assistant",
          content: "⚠️ Bağlantı hatası oluştu. Backend sunucusunun çalıştığından emin olun.",
        };
        setSessions((p) =>
          p.map((s) =>
            s.id === sid ? { ...s, messages: [...s.messages, errorMsg] } : s
          )
        );
        setStreaming("");
      } finally {
        setLoading(false);
      }
    },
    [input, loading, activeId, sessions]
  );

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    send();
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  };

  /* ===== RENDER ===== */
  return (
    <div className="app-layout">
      {/* MOBILE SIDEBAR OVERLAY */}
      {showMobileSidebar && (
        <div className="mobile-overlay" onClick={() => setShowMobileSidebar(false)} />
      )}
      {/* SIDEBAR */}
      <aside className={`sidebar ${showMobileSidebar ? 'mobile-open' : ''}`}>
        <div className="sidebar-header">
          <div className="sidebar-logo">
            <div className="sidebar-logo-icon">⚖️</div>
            <div>
              <h1>Hukuk AI</h1>
              <p>Emsal Karar Asistanı</p>
            </div>
          </div>
          <button className="new-chat-btn" onClick={newChat} id="new-chat-btn">
            ＋ Yeni Sohbet
          </button>
        </div>

        <div className="sidebar-chats">
          {sessions.map((s) => (
            <div
              key={s.id}
              className={`chat-item ${s.id === activeId ? "active" : ""}`}
              onClick={() => {
                setActiveId(s.id);
                setShowMobileSidebar(false);
                const last = s.messages.filter((m) => m.role === "assistant").pop();
                if (last?.sources) {
                  setActiveSources(last.sources);
                  setShowPanel(true);
                }
              }}
            >
              <span className="chat-item-text">💬 {s.title}</span>
              <button
                className="chat-item-delete"
                onClick={(e) => deleteChat(e, s.id)}
                title="Sohbeti sil"
              >
                ✕
              </button>
            </div>
          ))}
        </div>

        <div className="sidebar-footer">
          <div className="sidebar-stats">
            <div className="stat-row">
              <span className="stat-label">Emsal Karar</span>
              <span className="stat-value">{stats.total_kararlar.toLocaleString("tr-TR")}</span>
            </div>
            <div className="stat-row">
              <span className="stat-label">İndekslenmiş</span>
              <span className="stat-value">{stats.indexed_chunks.toLocaleString("tr-TR")}</span>
            </div>
          </div>
        </div>
      </aside>

      {/* MAIN */}
      <main className="main-content">
        <div className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-hamburger"
              onClick={() => setShowMobileSidebar((p) => !p)}
              id="mobile-menu-toggle"
            >
              ☰
            </button>
            <span className="topbar-title">
              {active ? active.title : "Hukuk AI — Emsal Karar Asistanı"}
            </span>
          </div>
          <div className="topbar-actions">
            <div className="daire-filter-wrapper">
              <button
                className={`topbar-btn ${selectedDaire ? 'active-filter' : ''}`}
                onClick={() => setShowDaireFilter((p) => !p)}
                id="toggle-daire-filter"
              >
                🏛️ {selectedDaire ? selectedDaire.slice(0, 25) + (selectedDaire.length > 25 ? '...' : '') : 'Daire Filtresi'}
              </button>
              {showDaireFilter && (
                <div className="daire-dropdown">
                  <div className="daire-dropdown-header">
                    <span>Daire Seçin</span>
                    <button onClick={() => setShowDaireFilter(false)}>✕</button>
                  </div>
                  <div
                    className={`daire-option ${selectedDaire === '' ? 'active' : ''}`}
                    onClick={() => { setSelectedDaire(''); setShowDaireFilter(false); }}
                  >
                    Tüm Daireler
                  </div>
                  <div className="daire-dropdown-list">
                    {daireler.map((d) => (
                      <div
                        key={d}
                        className={`daire-option ${selectedDaire === d ? 'active' : ''}`}
                        onClick={() => { setSelectedDaire(d); setShowDaireFilter(false); }}
                      >
                        {d}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
            <div className="year-filter-wrapper">
              <select
                className={`topbar-select ${yearFrom ? 'active-filter' : ''}`}
                value={yearFrom}
                onChange={(e) => setYearFrom(e.target.value)}
                id="year-from-filter"
              >
                <option value="">📅 Yıldan</option>
                {YEARS.map((y) => (
                  <option key={y} value={y}>{y}</option>
                ))}
              </select>
              <span className="year-separator">—</span>
              <select
                className={`topbar-select ${yearTo ? 'active-filter' : ''}`}
                value={yearTo}
                onChange={(e) => setYearTo(e.target.value)}
                id="year-to-filter"
              >
                <option value="">📅 Yıla</option>
                {YEARS.map((y) => (
                  <option key={y} value={y}>{y}</option>
                ))}
              </select>
              {(yearFrom || yearTo) && (
                <button
                  className="year-clear-btn"
                  onClick={() => { setYearFrom(''); setYearTo(''); }}
                  title="Yıl filtresini temizle"
                >
                  ✕
                </button>
              )}
            </div>
            <button
              className="topbar-btn"
              onClick={() => setShowPanel((p) => !p)}
              id="toggle-sources"
            >
              📋 Kaynaklar
            </button>
          </div>
        </div>

        <div className="chat-area">
          {!active || active.messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">⚖️</div>
              <h2>Hukuki Sorularınızı Sorun</h2>
              <p>
                788.973 emsal kararı analiz eden yapay zeka asistanınız. Hukuki
                konularda sorularınızı sorun, ilgili emsal kararları ve
                değerlendirmeleri anında alın.
              </p>
              <div className="welcome-cards">
                {SUGGESTIONS.map((s) => (
                  <div
                    key={s.title}
                    className="welcome-card"
                    onClick={() => send(s.desc)}
                  >
                    <div className="welcome-card-title">{s.title}</div>
                    <div className="welcome-card-desc">{s.desc}</div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="chat-messages">
              {active.messages.map((m, i) => (
                <div key={i} className={`message ${m.role}`}>
                  <div className={`message-avatar ${m.role}`}>
                    {m.role === "user" ? "👤" : "⚖️"}
                  </div>
                  <div className="message-body">
                    <div className="message-sender">
                      {m.role === "user" ? "SİZ" : "HUKUK AI"}
                    </div>
                    <div className="message-content markdown-body">
                      <ReactMarkdown>{m.content}</ReactMarkdown>
                    </div>
                    {m.sources && m.sources.length > 0 && (
                      <div className="sources-section">
                        <div className="sources-title">Kaynak Kararlar</div>
                        <div className="source-chips">
                          {m.sources.map((src, k) => (
                            <span
                              key={k}
                              className="source-chip"
                              onClick={() => openKararDetail(src.karar_id)}
                            >
                              {src.daire} — {src.esas_no}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              ))}

              {streaming && (
                <div className="message assistant streaming">
                  <div className="message-avatar assistant">⚖️</div>
                  <div className="message-body">
                    <div className="message-sender">HUKUK AI</div>
                    <div className="message-content markdown-body">
                      <ReactMarkdown>{streaming}</ReactMarkdown>
                    </div>
                  </div>
                </div>
              )}

              {loading && !streaming && (
                <div className="message assistant loading">
                  <div className="message-avatar assistant">⚖️</div>
                  <div className="message-body">
                    <div className="message-sender">HUKUK AI</div>
                    <div className="typing-indicator">
                      <div className="typing-dot" />
                      <div className="typing-dot" />
                      <div className="typing-dot" />
                    </div>
                  </div>
                </div>
              )}

              <div ref={chatEndRef} />
            </div>
          )}
        </div>

        <div className="input-area">
          <form className="input-container" onSubmit={handleSubmit}>
            <div className="input-box">
              <textarea
                ref={textareaRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Hukuki sorunuzu yazın..."
                rows={1}
                disabled={loading}
                id="chat-input"
              />
              <button
                type="submit"
                className="send-btn"
                disabled={loading || !input.trim()}
                id="send-btn"
              >
                ➤
              </button>
            </div>
            <div className="input-hint">
              Yanıtlar emsal karar veritabanından üretilmektedir — hukuki tavsiye niteliği taşımaz.
            </div>
          </form>
        </div>
      </main>

      {/* SOURCE PANEL */}
      <aside className={`source-panel ${!showPanel ? "hidden" : ""}`}>
        <div className="source-panel-header">
          <h3>📋 Kaynak Kararlar</h3>
          <button className="close-panel-btn" onClick={() => setShowPanel(false)} id="close-sources">
            ✕
          </button>
        </div>
        <div className="source-panel-content">
          {activeSources.length === 0 ? (
            <p style={{ color: "var(--text-muted)", fontSize: 13, textAlign: "center", padding: 20 }}>
              Bir soru sorduğunuzda ilgili emsal kararlar burada görünecek.
            </p>
          ) : (
            activeSources.map((src, i) => (
              <div
                key={i}
                className="source-card clickable"
                onClick={() => openKararDetail(src.karar_id, i)}
              >
                <div className="source-card-header">{src.daire}</div>
                <div className="source-card-meta">
                  <div className="source-meta-row">
                    <span className="source-meta-label">Esas No</span>
                    <span className="source-meta-value">{src.esas_no}</span>
                  </div>
                  <div className="source-meta-row">
                    <span className="source-meta-label">Karar No</span>
                    <span className="source-meta-value">{src.karar_no}</span>
                  </div>
                  <div className="source-meta-row">
                    <span className="source-meta-label">Tarih</span>
                    <span className="source-meta-value">{src.karar_tarihi}</span>
                  </div>
                </div>
                {src.snippet && (
                  <div className="source-card-snippet">{src.snippet}</div>
                )}
                <div className="source-card-score">
                  <div className="score-bar">
                    <div
                      className="score-fill"
                      style={{ width: `${Math.max(src.relevance_score * 100, 10)}%` }}
                    />
                  </div>
                  <span className="score-text">
                    {(src.relevance_score * 100).toFixed(0)}%
                  </span>
                </div>
                <div className="source-card-action">Tam metni görüntüle →</div>
              </div>
            ))
          )}
        </div>
      </aside>

      {/* KARAR DETAIL MODAL */}
      {(kararDetail || loadingKarar) && (
        <div className="modal-overlay" onClick={() => { setKararDetail(null); setLoadingKarar(false); }}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div className="modal-header-left">
                <h2>📄 Karar Detayı</h2>
                {activeSources.length > 1 && (
                  <span className="modal-counter">
                    {modalIndex + 1} / {activeSources.length}
                  </span>
                )}
              </div>
              <div className="modal-header-right">
                {kararDetail && (
                  <div className="modal-actions-wrapper" style={{ display: 'flex', gap: '6px', marginRight: '8px' }}>
                    <button
                      className="topbar-btn active-filter"
                      onClick={copyToClipboard}
                      title="Karar metnini kopyala"
                      style={{ padding: '6px 12px', display: 'flex', alignItems: 'center', gap: '4px' }}
                    >
                      {copied ? "✅ Kopyalandı!" : "📋 Kopyala"}
                    </button>
                    <button
                      className="topbar-btn"
                      onClick={printDecision}
                      title="Karar metnini yazdır"
                      style={{ padding: '6px 12px', display: 'flex', alignItems: 'center', gap: '4px' }}
                    >
                      🖨️ Yazdır
                    </button>
                  </div>
                )}
                {activeSources.length > 1 && (
                  <div className="modal-nav">
                    <button
                      className="modal-nav-btn"
                      onClick={() => navigateModal(-1)}
                      disabled={modalIndex <= 0}
                      title="Önceki karar"
                    >
                      ←
                    </button>
                    <button
                      className="modal-nav-btn"
                      onClick={() => navigateModal(1)}
                      disabled={modalIndex >= activeSources.length - 1}
                      title="Sonraki karar"
                    >
                      →
                    </button>
                  </div>
                )}
                <button
                  className="modal-close"
                  onClick={() => { setKararDetail(null); setLoadingKarar(false); }}
                >
                  ✕
                </button>
              </div>
            </div>

            {loadingKarar && !kararDetail ? (
              <div className="modal-loading">
                <div className="typing-indicator">
                  <div className="typing-dot" />
                  <div className="typing-dot" />
                  <div className="typing-dot" />
                </div>
                <p>Karar metni yükleniyor...</p>
              </div>
            ) : kararDetail ? (
              <>
                <div className="modal-meta">
                  <div className="modal-meta-item">
                    <span className="modal-meta-label">Daire</span>
                    <span className="modal-meta-value">{kararDetail.daire}</span>
                  </div>
                  <div className="modal-meta-item">
                    <span className="modal-meta-label">Esas No</span>
                    <span className="modal-meta-value">{kararDetail.esas_no}</span>
                  </div>
                  <div className="modal-meta-item">
                    <span className="modal-meta-label">Karar No</span>
                    <span className="modal-meta-value">{kararDetail.karar_no}</span>
                  </div>
                  <div className="modal-meta-item">
                    <span className="modal-meta-label">Tarih</span>
                    <span className="modal-meta-value">{kararDetail.karar_tarihi}</span>
                  </div>
                </div>
                <div className="modal-body">
                  {kararDetail.metin?.split("\n").map((line, i) => (
                    <p key={i}>{highlightTerms.length > 0 ? highlightText(line, highlightTerms) : (line || "\u00A0")}</p>
                  ))}
                </div>
              </>
            ) : null}
          </div>
        </div>
      )}
    </div>
  );
}

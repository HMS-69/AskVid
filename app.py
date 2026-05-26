import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from dotenv import load_dotenv
import re

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AskVid — AI Chat",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Manrope:wght@300;400;600;700;800&display=swap');

:root {
    --bg:         #07080c;
    --bg2:        #0c0e14;
    --surface:    #10131a;
    --surface2:   #141820;
    --border:     #1a1f2e;
    --border2:    #222840;
    --green:      #00e87a;
    --green-dim:  #00e87a1a;
    --green-glow: #00e87a35;
    --amber:      #f5a623;
    --amber-dim:  #f5a62315;
    --text:       #c8d0de;
    --bright:     #e8edf5;
    --muted:      #48526a;
    --muted2:     #2c3348;
    --mono:       'DM Mono', monospace;
    --sans:       'Manrope', sans-serif;
    --r:          10px;
    --rsm:        7px;
}
*, *::before, *::after { box-sizing: border-box; }
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main { background: var(--bg) !important; }
body { color: var(--text) !important; font-family: var(--sans) !important; }
#MainMenu, footer, header,
[data-testid="stDecoration"],
[data-testid="stToolbar"] { display: none !important; visibility: hidden !important; }
[data-testid="stAppViewContainer"] > .main .block-container {
    padding: 0 2.5rem 4rem !important;
    max-width: 1380px !important;
}
/* scanlines */
[data-testid="stAppViewContainer"]::after {
    content: '';
    position: fixed; inset: 0;
    background: repeating-linear-gradient(0deg, transparent 0px, transparent 3px,
        rgba(0,232,122,.007) 3px, rgba(0,232,122,.007) 4px);
    pointer-events: none; z-index: 9999;
}

/* HEADER */
.av-hdr { padding: 2.8rem 0 2.2rem; border-bottom: 1px solid var(--border); margin-bottom: 2.5rem; }
.av-hdr-row { display: flex; align-items: center; gap: 1.25rem; }
.av-icon {
    width: 50px; height: 50px; flex-shrink: 0;
    background: var(--green-dim); border: 1px solid #00e87a28;
    border-radius: 12px; display: flex; align-items: center; justify-content: center;
    font-size: 1.5rem; box-shadow: 0 0 24px var(--green-glow);
}
.av-titles { flex: 1; }
.av-titles h1 {
    font-family: var(--sans) !important; font-size: 1.9rem !important;
    font-weight: 800 !important; letter-spacing: -0.5px;
    color: var(--bright) !important; margin: 0 !important; padding: 0 !important; line-height: 1.1 !important;
}
.av-titles h1 em { font-style: normal; color: var(--green); }
.av-titles p { font-family: var(--mono); font-size: 0.72rem; color: var(--muted); margin: 5px 0 0; }
.av-chip {
    display: flex; align-items: center; gap: 7px;
    background: var(--surface); border: 1px solid var(--border2);
    border-radius: 8px; padding: 8px 14px;
    font-family: var(--mono); font-size: 0.7rem; color: var(--muted); white-space: nowrap;
}
.av-chip b { color: var(--green); font-weight: 500; }
.av-chip .led {
    width: 6px; height: 6px; background: var(--green);
    border-radius: 50%; box-shadow: 0 0 6px var(--green);
    animation: blink 3s infinite;
}
@keyframes blink { 0%,90%,100%{opacity:1;} 95%{opacity:.2;} }

/* LABELS */
.av-lbl {
    font-family: var(--mono); font-size: 0.67rem; letter-spacing: 2.5px;
    text-transform: uppercase; color: var(--muted);
    margin-bottom: 10px; display: flex; align-items: center; gap: 8px;
}
.av-lbl .sl { color: var(--green); opacity: .7; }
.av-lbl::after { content: ''; flex: 1; height: 1px; background: var(--border); }

/* INPUTS */
[data-testid="stTextInput"] > div > div {
    background: var(--bg2) !important; border: 1px solid var(--border2) !important;
    border-radius: var(--r) !important; transition: border-color .2s, box-shadow .2s !important;
}
[data-testid="stTextInput"] > div > div:focus-within {
    border-color: var(--green) !important; box-shadow: 0 0 0 3px var(--green-dim) !important;
}
[data-testid="stTextInput"] input {
    color: var(--bright) !important; font-family: var(--mono) !important;
    font-size: .9rem !important; background: transparent !important;
}
[data-testid="stTextInput"] input::placeholder { color: var(--muted) !important; }
textarea {
    background: var(--bg2) !important; border: 1px solid var(--border2) !important;
    border-radius: var(--r) !important; color: var(--text) !important;
    font-family: var(--mono) !important; font-size: .82rem !important;
}

/* BUTTONS */
[data-testid="stButton"] > button,
[data-testid="stFormSubmitButton"] > button {
    width: 100% !important; font-family: var(--mono) !important;
    font-weight: 500 !important; font-size: .8rem !important;
    letter-spacing: 1.2px !important; text-transform: uppercase !important;
    padding: .65rem 1rem !important; border-radius: var(--r) !important;
    cursor: pointer !important; transition: all .18s ease !important;
    background: var(--green) !important; color: #07080c !important;
    border: none !important; box-shadow: 0 2px 16px var(--green-dim) !important;
}
[data-testid="stButton"] > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background: #1fffa0 !important; box-shadow: 0 4px 24px var(--green-glow) !important;
    transform: translateY(-1px) !important;
}
[data-testid="stButton"] > button:active { transform: translateY(0) !important; }

.btn-ghost [data-testid="stButton"] > button {
    background: transparent !important; color: var(--muted) !important;
    border: 1px solid var(--border2) !important; box-shadow: none !important;
}
.btn-ghost [data-testid="stButton"] > button:hover {
    color: var(--text) !important; border-color: var(--muted2) !important;
    background: var(--surface) !important; transform: translateY(-1px) !important;
}
.btn-amber [data-testid="stButton"] > button {
    background: transparent !important; color: var(--amber) !important;
    border: 1px solid #f5a62328 !important; box-shadow: none !important;
}
.btn-amber [data-testid="stButton"] > button:hover {
    background: var(--amber-dim) !important; border-color: var(--amber) !important;
    transform: translateY(-1px) !important;
}

/* CARDS */
.av-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--r); padding: 1.1rem 1.4rem; margin-bottom: 1rem;
}
.av-card.g { border-left: 2px solid var(--green); }

/* STATS */
.av-stats { display: flex; gap: 8px; flex-wrap: wrap; margin: .75rem 0 1.25rem; }
.av-stat {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--rsm); padding: 5px 12px;
    font-family: var(--mono); font-size: .75rem; color: var(--muted);
}
.av-stat b { color: var(--bright); font-weight: 500; }
.av-stat.hi { border-color: #00e87a28; background: var(--green-dim); color: var(--green); }
.av-stat.hi b { color: var(--green); }

/* EMPTY */
.av-empty {
    background: var(--surface); border: 1px dashed var(--border2);
    border-radius: var(--r); padding: 3.5rem 2rem; text-align: center;
}
.av-empty-icon { font-size: 2.4rem; margin-bottom: 1rem; opacity: .35; }
.av-empty-ttl {
    font-family: var(--mono); font-size: .75rem; letter-spacing: 3px;
    text-transform: uppercase; color: var(--muted); margin-bottom: .5rem;
}
.av-empty-sub { font-size: .85rem; color: var(--muted); font-weight: 300; line-height: 1.7; }
.av-empty-sub b { color: var(--text); font-weight: 600; }

/* CHAT */
.av-chat {
    max-height: 440px; overflow-y: auto;
    display: flex; flex-direction: column; gap: 10px;
    padding: 1.1rem; background: var(--surface);
    border: 1px solid var(--border); border-radius: var(--r); margin-bottom: .9rem;
}
.av-chat::-webkit-scrollbar { width: 3px; }
.av-chat::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }

.av-msg { display: flex; gap: 10px; align-items: flex-start; animation: mi .2s ease both; }
.av-msg.u { flex-direction: row-reverse; }
@keyframes mi { from{opacity:0;transform:translateY(5px);} to{opacity:1;transform:translateY(0);} }

.av-av {
    width: 28px; height: 28px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-family: var(--mono); font-size: .62rem; font-weight: 500; flex-shrink: 0;
}
.av-msg.u .av-av { background: var(--green-dim); color: var(--green); border: 1px solid #00e87a22; }
.av-msg.b .av-av { background: var(--surface2); color: var(--muted); border: 1px solid var(--border2); }

.av-bub {
    padding: 9px 14px; border-radius: 10px;
    font-size: .87rem; line-height: 1.7; max-width: 83%;
}
.av-msg.u .av-bub {
    background: var(--green-dim); border: 1px solid #00e87a20;
    color: var(--bright); border-bottom-right-radius: 3px;
}
.av-msg.b .av-bub {
    background: var(--surface2); border: 1px solid var(--border2);
    color: var(--text); border-bottom-left-radius: 3px;
    font-family: var(--mono); font-size: .84rem;
}

/* MISC */
hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }
[data-testid="stExpander"] {
    background: var(--surface) !important; border: 1px solid var(--border) !important;
    border-radius: var(--rsm) !important;
}
[data-testid="stExpander"] summary {
    color: var(--muted) !important; font-family: var(--mono) !important; font-size: .78rem !important;
}
[data-testid="stSpinner"] > div { border-top-color: var(--green) !important; }
[data-testid="stHorizontalBlock"] { gap: 1.2rem !important; }

@media (max-width: 768px) {
    [data-testid="stAppViewContainer"] > .main .block-container { padding: 0 1rem 3rem !important; }
    .av-chip { display: none; }
    .av-chat { max-height: 300px; }
    .av-titles h1 { font-size: 1.5rem !important; }
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def extract_video_id(s: str) -> str:
    for p in [r"(?:v=|youtu\.be/|embed/|shorts/)([A-Za-z0-9_-]{11})", r"^([A-Za-z0-9_-]{11})$"]:
        m = re.search(p, s.strip())
        if m:
            return m.group(1)
    return s.strip()

@st.cache_resource(show_spinner=False)
def load_llm():
    return ChatGroq(model_name="llama-3.3-70b-versatile")

@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def fetch_transcript(video_id: str) -> str:
    ytt = YouTubeTranscriptApi()
    return " ".join([i.text for i in ytt.fetch(video_id)])

def build_vectorstore(text: str, embeddings):
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_text(text)
    return FAISS.from_texts(texts=chunks, embedding=embeddings), len(chunks)

def answer_question(query: str, vectorstore, llm) -> str:
    prompt = ChatPromptTemplate([
        ("system",
         "You're a YouTube video chatbot made by HMS. Answer only if related to the video "
         "in 20-30 words, otherwise say I DON'T KNOW. Context: {context}"),
        ("human", "Question : {input}"),
    ])
    rag = create_retrieval_chain(
        vectorstore.as_retriever(search_kwargs={"k": 3}),
        create_stuff_documents_chain(llm, prompt)
    )
    return rag.invoke({"input": query})["answer"]


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
_def = {"transcript": None, "vectorstore": None, "chunk_count": 0,
        "video_id": "", "chat_history": [], "loaded": False}
for k, v in _def.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="av-hdr">
    <div class="av-hdr-row">
        <div class="av-icon">⬡</div>
        <div class="av-titles">
            <h1>Ask<em>Vid</em></h1>
            <p>// youtube rag chatbot &nbsp;·&nbsp; groq llama-3.3-70b &nbsp;·&nbsp; faiss retrieval</p>
        </div>
        <div class="av-chip">
            <span class="led"></span>
            model: <b>llama-3.3-70b</b>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Layout
# ─────────────────────────────────────────────────────────────────────────────
left, right = st.columns([1, 1.2], gap="large")

# ── LEFT ──────────────────────────────────────────────────────────────────────
with left:
    st.markdown('<div class="av-lbl"><span class="sl">//</span> video input</div>',
                unsafe_allow_html=True)

    video_input = st.text_input("vid", label_visibility="collapsed",
                                placeholder="youtube.com/watch?v=...  or  bare video ID")

    c1, c2 = st.columns([5, 2], gap="small")
    with c1:
        load_btn = st.button("⬡  Load Video", key="load", use_container_width=True)
    with c2:
        st.markdown('<div class="btn-ghost">', unsafe_allow_html=True)
        reset_btn = st.button("↺ Reset", key="reset", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if reset_btn:
        for k, v in _def.items():
            st.session_state[k] = v
        st.rerun()

    if load_btn:
        if not video_input.strip():
            st.warning("Enter a YouTube URL or video ID.")
        else:
            vid = extract_video_id(video_input)
            st.session_state.video_id = vid
            with st.spinner("Fetching transcript…"):
                try:
                    st.session_state.transcript = fetch_transcript(vid)
                except TranscriptsDisabled:
                    st.error("⚠️ Captions are disabled for this video.")
                    st.stop()
                except Exception as e:
                    st.error(f"⚠️ {e}")
                    st.stop()
            with st.spinner("Building FAISS index…"):
                vs, n = build_vectorstore(st.session_state.transcript, load_embeddings())
                st.session_state.vectorstore  = vs
                st.session_state.chunk_count  = n
            st.session_state.loaded       = True
            st.session_state.chat_history = []
            st.rerun()

    if st.session_state.loaded:
        wc = len(st.session_state.transcript.split())
        st.markdown(f"""
        <div class="av-stats">
            <div class="av-stat hi">⬡ <b>{st.session_state.video_id}</b></div>
            <div class="av-stat">words <b>{wc:,}</b></div>
            <div class="av-stat">chunks <b>{st.session_state.chunk_count}</b></div>
            <div class="av-stat">k <b>3</b></div>
        </div>""", unsafe_allow_html=True)

        with st.expander("// view raw transcript"):
            st.text_area("tx", value=st.session_state.transcript,
                         height=180, label_visibility="collapsed", disabled=True)
    else:
        st.markdown("""
        <div style="margin-top:1.5rem">
        <div class="av-card g">
            <div style="font-family:var(--mono);font-size:.67rem;letter-spacing:2px;
                        text-transform:uppercase;color:var(--green);margin-bottom:.5rem">
                // how it works
            </div>
            <div style="font-size:.85rem;color:var(--muted);line-height:1.9;font-weight:300">
                1&nbsp; Paste any YouTube URL or video ID<br>
                2&nbsp; Click <b style="color:var(--text)">Load Video</b> — transcript is fetched<br>
                3&nbsp; A FAISS vector index is built locally<br>
                4&nbsp; Ask questions — Groq retrieves &amp; answers fast
            </div>
        </div>
        </div>""", unsafe_allow_html=True)


# ── RIGHT ─────────────────────────────────────────────────────────────────────
with right:
    st.markdown('<div class="av-lbl"><span class="sl">//</span> chat interface</div>',
                unsafe_allow_html=True)

    if not st.session_state.loaded:
        st.markdown("""
        <div class="av-empty">
            <div class="av-empty-icon">⬡</div>
            <div class="av-empty-ttl">awaiting video</div>
            <div class="av-empty-sub">
                Load a YouTube video on the left<br>
                to start asking questions about it.
            </div>
        </div>""", unsafe_allow_html=True)
    else:
        # Chat messages
        if st.session_state.chat_history:
            rows = ""
            for m in st.session_state.chat_history:
                cls  = "u" if m["role"] == "user" else "b"
                av   = "YOU" if m["role"] == "user" else "AI"
                body = m["content"].replace("<","&lt;").replace(">","&gt;")
                rows += f"""
                <div class="av-msg {cls}">
                    <div class="av-av">{av}</div>
                    <div class="av-bub">{body}</div>
                </div>"""
            st.markdown(f'<div class="av-chat">{rows}</div>', unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="text-align:center;padding:2rem 0;font-family:var(--mono);
                        font-size:.75rem;letter-spacing:1.5px;color:var(--muted);">
                // ready · ask your first question ↓
            </div>""", unsafe_allow_html=True)

        # Form
        with st.form("chat_form", clear_on_submit=True):
            query = st.text_input("q", label_visibility="collapsed",
                                  placeholder="e.g.  What is the main topic discussed?")
            send  = st.form_submit_button("⬡  Send", use_container_width=True)

        if send and query.strip():
            st.session_state.chat_history.append({"role": "user", "content": query})
            with st.spinner("retrieving · generating…"):
                ans = answer_question(query, st.session_state.vectorstore, load_llm())
            st.session_state.chat_history.append({"role": "bot", "content": ans})
            st.rerun()

        if st.session_state.chat_history:
            st.markdown('<div class="btn-amber">', unsafe_allow_html=True)
            if st.button("⬡  Clear Chat", key="clr", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
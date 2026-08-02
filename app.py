import os
import streamlit as st
from dotenv import load_dotenv
import importlib
import utils.ingestion
import utils.vectorstore
import utils.rag_chain

importlib.reload(utils.ingestion)
importlib.reload(utils.vectorstore)
importlib.reload(utils.rag_chain)

from utils.ingestion import load_documents
from utils.vectorstore import build_vectorstore, get_embeddings
from utils.rag_chain import get_rag_chain

load_dotenv()

# Pre-warm the embedding model at startup (runs once, cached for session)
if "embeddings_loaded" not in st.session_state:
    with st.spinner("🔧 Loading AI models (first time only)..."):
        get_embeddings()
    st.session_state.embeddings_loaded = True

# Page configuration
st.set_page_config(
    page_title="AI Buddy | Smart Digital Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern dark-mode AI Chatbot UI with glowing mint green accents
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

/* Global Styles & Dark Mode Theme */
html, body, [data-testid="stAppViewContainer"] {
    background: #0B0E14 !important;
    background-image: 
        radial-gradient(circle at 50% 15%, rgba(0, 255, 157, 0.07) 0%, transparent 55%),
        radial-gradient(circle at 80% 70%, rgba(16, 185, 129, 0.05) 0%, transparent 40%) !important;
    font-family: 'Inter', sans-serif !important;
    color: #E2E8F0 !important;
}

[data-testid="stHeader"] {
    background: rgba(11, 14, 20, 0.8) !important;
    backdrop-filter: blur(12px) !important;
}

/* Sidebar Custom Styling */
[data-testid="stSidebar"] {
    background: #11151F !important;
    border-right: 1px solid rgba(0, 255, 157, 0.12) !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
    color: #F8FAFC !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700 !important;
}

/* Brand Header */
.brand-header {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 12px 0 20px 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    margin-bottom: 24px;
}

.brand-icon {
    width: 44px;
    height: 44px;
    background: linear-gradient(135deg, #00FF9D 0%, #00B894 100%);
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 0 20px rgba(0, 255, 157, 0.35);
    font-size: 24px;
}

.brand-title {
    font-family: 'Outfit', sans-serif;
    font-size: 22px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.5px;
}

.brand-badge {
    background: rgba(0, 255, 157, 0.15);
    color: #00FF9D;
    font-size: 10px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 20px;
    border: 1px solid rgba(0, 255, 157, 0.3);
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Hero Section / Avatar Showcase */
.hero-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 30px 20px 20px 20px;
    margin-bottom: 20px;
}

.avatar-wrapper {
    position: relative;
    width: 140px;
    height: 140px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.avatar-glow {
    position: absolute;
    width: 160px;
    height: 160px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(0, 255, 157, 0.3) 0%, rgba(0, 255, 157, 0) 70%);
    animation: pulseGlow 3s infinite alternate ease-in-out;
}

@keyframes pulseGlow {
    0% { transform: scale(0.9); opacity: 0.5; }
    100% { transform: scale(1.15); opacity: 0.9; }
}

.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: 36px;
    font-weight: 800;
    background: linear-gradient(135deg, #FFFFFF 30%, #00FF9D 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 12px;
    letter-spacing: -0.5px;
}

.hero-subtitle {
    font-size: 15px;
    color: #94A3B8;
    max-width: 580px;
    line-height: 1.6;
    margin-bottom: 24px;
}

/* Section Title */
.section-label {
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #00FF9D;
    margin-bottom: 14px;
    text-align: center;
}

/* Custom Buttons & Suggestion Chips */
.stButton > button {
    background: #161B26 !important;
    color: #E2E8F0 !important;
    border: 1px solid rgba(0, 255, 157, 0.2) !important;
    border-radius: 12px !important;
    padding: 10px 18px !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2) !important;
    width: 100% !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0, 255, 157, 0.15) 0%, rgba(16, 185, 129, 0.1) 100%) !important;
    border-color: #00FF9D !important;
    color: #00FF9D !important;
    box-shadow: 0 0 20px rgba(0, 255, 157, 0.25) !important;
    transform: translateY(-2px) !important;
}

/* Primary Button Styling */
.primary-btn button {
    background: linear-gradient(135deg, #00FF9D 0%, #00B894 100%) !important;
    color: #0B0E14 !important;
    font-weight: 700 !important;
    border: none !important;
    box-shadow: 0 0 20px rgba(0, 255, 157, 0.4) !important;
}

.primary-btn button:hover {
    background: linear-gradient(135deg, #00E68D 0%, #00A383 100%) !important;
    color: #0B0E14 !important;
    box-shadow: 0 0 28px rgba(0, 255, 157, 0.6) !important;
    transform: translateY(-2px) !important;
}

/* Chat Messages Container */
[data-testid="stChatMessage"] {
    background: #141923 !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    border-radius: 16px !important;
    padding: 16px 20px !important;
    margin-bottom: 14px !important;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2) !important;
}

/* Assistant Message Accent */
[data-testid="stChatMessage"][aria-label*="assistant"] {
    background: #161C2A !important;
    border-left: 3px solid #00FF9D !important;
    box-shadow: 0 0 20px rgba(0, 255, 157, 0.08) !important;
}

/* User Message Accent */
[data-testid="stChatMessage"][aria-label*="user"] {
    background: #1A2130 !important;
    border-right: 3px solid #3B82F6 !important;
}

/* File Uploader Container */
[data-testid="stFileUploader"] {
    background: #141923 !important;
    border: 1px dashed rgba(0, 255, 157, 0.3) !important;
    border-radius: 14px !important;
    padding: 12px !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: #00FF9D !important;
    box-shadow: 0 0 15px rgba(0, 255, 157, 0.15) !important;
}

/* Input Bar Customization */
[data-testid="stChatInput"] input {
    background: #141923 !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(0, 255, 157, 0.25) !important;
    border-radius: 14px !important;
}

[data-testid="stChatInput"] input:focus {
    border-color: #00FF9D !important;
    box-shadow: 0 0 20px rgba(0, 255, 157, 0.3) !important;
}

/* Expander / Source Citations */
.streamlit-expanderHeader {
    background: #111622 !important;
    border-radius: 8px !important;
    color: #00FF9D !important;
    font-weight: 600 !important;
    border: 1px solid rgba(0, 255, 157, 0.15) !important;
}

/* Status Cards & Banners */
.status-banner {
    background: rgba(0, 255, 157, 0.08);
    border: 1px solid rgba(0, 255, 157, 0.3);
    border-radius: 12px;
    padding: 14px 18px;
    color: #00FF9D;
    font-weight: 600;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 10px;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "files_processed" not in st.session_state:
    st.session_state.files_processed = False
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# Sidebar Navigation
with st.sidebar:
    st.markdown("""
        <div class="brand-header">
            <div class="brand-icon">🤖</div>
            <div>
                <div class="brand-title">AI Buddy</div>
                <div class="brand-badge">Digital Assistant</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.subheader("📁 Upload Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, CSV, or TXT",
        type=["pdf", "docx", "csv", "txt"],
        accept_multiple_files=True
    )

    st.markdown('<div class="primary-btn">', unsafe_allow_html=True)
    process_clicked = st.button("⚡ Process Documents")
    st.markdown('</div>', unsafe_allow_html=True)

    if process_clicked and uploaded_files:
        os.makedirs("data", exist_ok=True)
        file_paths = []
        for f in uploaded_files:
            path = os.path.join("data", f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            file_paths.append(path)

        status_box = st.sidebar.empty()
        try:
            with st.spinner("Processing documents..."):
                status_box.info("📄 Step 1/3: Extracting document text...")
                docs = load_documents(file_paths)
                if not docs:
                    status_box.error("⚠️ Could not extract text from the file(s). Check if PDF contains selectable text.")
                else:
                    status_box.info(f"⚡ Step 2/3: Indexing {len(docs)} section(s) locally...")
                    vectordb = build_vectorstore(docs)
                    status_box.info("🤖 Step 3/3: Initializing AI Chatbot...")
                    st.session_state.qa_chain = get_rag_chain(vectordb)
                    st.session_state.files_processed = True
                    status_box.empty()
                    st.sidebar.success(f"✅ Ready! Processed {len(file_paths)} file(s).")
        except Exception as e:
            status_box.error(f"❌ Error: {e}")

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# Main Viewport Showcase
if not st.session_state.chat_history:
    st.markdown("""
        <div class="hero-container">
            <div class="avatar-wrapper">
                <div class="avatar-glow"></div>
                <svg width="120" height="120" viewBox="0 0 120 120" fill="none" xmlns="http://www.w3.org/2000/svg">
                  <defs>
                    <linearGradient id="bodyGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                      <stop offset="0%" stop-color="#1E2638" />
                      <stop offset="100%" stop-color="#111520" />
                    </linearGradient>
                    <filter id="glow" x="-20%" y="-20%" width="140%" height="140%">
                      <feGaussianBlur stdDeviation="6" result="blur" />
                      <feComposite in="SourceGraphic" in2="blur" operator="over" />
                    </filter>
                  </defs>
                  <circle cx="60" cy="60" r="54" stroke="#00FF9D" stroke-width="1.5" stroke-dasharray="6 6" opacity="0.4" />
                  <rect x="25" y="32" width="70" height="56" rx="20" fill="url(#bodyGrad)" stroke="#00FF9D" stroke-width="2" filter="url(#glow)" />
                  <line x1="60" y1="32" x2="60" y2="18" stroke="#00FF9D" stroke-width="3" stroke-linecap="round" />
                  <circle cx="60" cy="16" r="5" fill="#00FF9D" filter="url(#glow)" />
                  <rect x="33" y="40" width="54" height="38" rx="12" fill="#0B0E14" stroke="rgba(0,255,157,0.3)" stroke-width="1.5" />
                  <circle cx="48" cy="56" r="6" fill="#00FF9D" filter="url(#glow)" />
                  <circle cx="72" cy="56" r="6" fill="#00FF9D" filter="url(#glow)" />
                  <circle cx="50" cy="54" r="2" fill="#FFFFFF" />
                  <circle cx="74" cy="54" r="2" fill="#FFFFFF" />
                  <path d="M 52 66 Q 60 72 68 66" stroke="#00FF9D" stroke-width="2.5" stroke-linecap="round" fill="none" />
                  <circle cx="40" cy="64" r="3" fill="rgba(0,255,157,0.25)" />
                  <circle cx="80" cy="64" r="3" fill="rgba(0,255,157,0.25)" />
                </svg>
            </div>
            <h1 class="hero-title">Your smart AI buddy for all things digital</h1>
            <p class="hero-subtitle">Upload your documents in the sidebar to get instant answers, data extraction, summaries, and intelligent insights powered by RAG technology.</p>
        </div>
    """, unsafe_allow_html=True)

    if not st.session_state.files_processed:
        st.markdown("""
            <div class="status-banner">
                <span>💡</span> Upload PDF, DOCX, CSV or TXT documents in the sidebar and click <strong>Process Documents</strong> to begin asking questions.
            </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">Suggested Queries</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("📄 Summarize document"):
            st.session_state.pending_prompt = "Summarize the key points and findings from the uploaded document."
            st.rerun()
    with c2:
        if st.button("💡 Key Takeaways"):
            st.session_state.pending_prompt = "What are the top 5 key takeaways from these documents?"
            st.rerun()
    with c3:
        if st.button("🔍 Find Action Items"):
            st.session_state.pending_prompt = "List all action items, decisions, or recommendations found in the text."
            st.rerun()
    with c4:
        if st.button("❓ Explain Main Concepts"):
            st.session_state.pending_prompt = "Explain the main concepts covered in the uploaded files in simple terms."
            st.rerun()

# Display Chat History
for msg in st.session_state.chat_history:
    avatar_icon = "👤" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar_icon):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📌 Source Citations"):
                for src in msg["sources"]:
                    page = src.get("page", "N/A")
                    st.markdown(f"**File:** `{src['source']}` | **Page/Chunk:** `{page}`")
                    st.code(src["snippet"][:500], language="text")

# Determine active prompt (from input or chip)
user_prompt = st.chat_input("Ask your AI Buddy anything about your documents...")

if st.session_state.pending_prompt:
    user_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_prompt:
    if not st.session_state.files_processed or not st.session_state.qa_chain:
        st.warning("⚠️ Please upload and process documents in the sidebar first!")
    else:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_prompt)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🤖 Thinking..."):
                try:
                    result = st.session_state.qa_chain.invoke({"question": user_prompt})
                    answer = result["answer"]
                    source_docs = result.get("source_documents", [])

                    st.markdown(answer)

                    sources = []
                    for doc in source_docs:
                        sources.append({
                            "source": doc.metadata.get("source", "Unknown"),
                            "page": doc.metadata.get("page", "N/A"),
                            "snippet": doc.page_content
                        })

                    if sources:
                        with st.expander("📌 Source Citations"):
                            for s in sources:
                                st.markdown(f"**File:** `{s['source']}` | **Page/Chunk:** `{s['page']}`")
                                st.code(s["snippet"][:500], language="text")

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                except Exception as err:
                    st.error(f"❌ Error invoking RAG chain: {err}")


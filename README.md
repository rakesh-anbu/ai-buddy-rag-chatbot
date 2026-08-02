# AI Buddy: Multi-Format Conversational RAG Assistant 🤖

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-121011?style=for-the-badge&logo=chainlink&logoColor=white)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorStore-FF6600?style=for-the-badge)](https://www.trychroma.com/)
[![Google Gemini](https://img.shields.io/badge/Google_Gemini-LLM-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

An production-grade Retrieval-Augmented Generation (RAG) conversational digital assistant built with **Streamlit**, **LangChain**, **HuggingFace Embeddings**, **ChromaDB**, and **Google Gemini LLM**. 

**AI Buddy** enables users to upload custom knowledge bases (`PDF`, `DOCX`, `CSV`, `TXT`), index document chunks with semantic vector representations, and query their files in natural language with strict source context grounding and exact citations.

---

## 🌟 Key Features

- **Multi-Format Ingestion**: Supports extracting and parsing text from `.pdf`, `.docx`, `.csv`, and `.txt` files automatically.
- **Robust Fallback PDF Parsing**: Uses `PyPDF2` as the fast primary loader with automatic fallback to `pdfplumber` for complex document layouts.
- **Semantic Text Chunking**: Employs `RecursiveCharacterTextSplitter` (6000 character chunks with 200 character overlap) to preserve contextual boundaries.
- **In-Memory Vector Search**: Pre-warms `paraphrase-MiniLM-L3-v2` dense vector embeddings and indexes chunks in an isolated in-memory `Chroma` vector database.
- **Conversational RAG Memory**: Integrated `ConversationalRetrievalChain` with `ConversationBufferMemory` to sustain multi-turn conversational context.
- **Source-Grounded Answers & Citations**: Answers questions using only verified document context, reducing hallucinations, and renders interactive source citations with exact file names, page numbers, and chunk previews.
- **Modern Dark-Mode UI**: Sleek, glassmorphic Streamlit interface with dynamic glowing green accents, pre-built prompt suggestions, and responsive sidebar document management.

---

## 🏗️ Architecture Diagram

```mermaid
flowchart TD
    subgraph Client ["Client Interface (Streamlit)"]
        UI["🖥️ Streamlit UI"]
        Uploader["📁 Document Uploader (PDF, DOCX, CSV, TXT)"]
        ChatInput["💬 User Query Input"]
    end

    subgraph DataPipeline ["Ingestion & Vector Indexing"]
        Ingest["📄 Document Ingestion (PyPDF2 / pdfplumber / docx / CSVLoader / TextLoader)"]
        Chunker["✂️ RecursiveCharacterTextSplitter (chunk_size: 6000, overlap: 200)"]
        Embedder["🧠 Embeddings Model (HuggingFace paraphrase-MiniLM-L3-v2)"]
        VDB[("⚡ In-Memory Chroma Vector Store")]
    end

    subgraph RetrievalEngine ["RAG & LLM Chain"]
        Retriever["🔍 Vector Similarity Retriever (Top-K = 4)"]
        Memory["🧠 ConversationBufferMemory (Chat History)"]
        LLM["🤖 Google Gemini LLM (gemini-flash-latest)"]
        RAGChain["⚙️ ConversationalRetrievalChain"]
    end

    Uploader --> Ingest
    Ingest --> Chunker
    Chunker --> Embedder
    Embedder --> VDB

    ChatInput --> RAGChain
    RAGChain --> Retriever
    VDB -->|Top 4 Relevant Chunks| Retriever
    Retriever -->|Context Pass| RAGChain
    Memory <-->|Chat History| RAGChain
    RAGChain --> LLM
    LLM -->|Grounded Answer + Sources| UI
```

---

## ⚙️ How RAG Works in This Project

1. **Ingestion**: Documents (`.pdf`, `.docx`, `.csv`, `.txt`) are parsed into normalized LangChain `Document` objects containing raw text and metadata (file source name and page number).
2. **Chunking**: Text is split into overlapping chunks to capture semantic context across boundaries.
3. **Embedding**: Sentence-transformer model (`paraphrase-MiniLM-L3-v2`) converts text chunks into normalized high-dimensional dense vector embeddings.
4. **Vector Storage**: Chunks and embeddings are stored in an in-memory Chroma DB session.
5. **Retrieval**: The user's query is embedded on-the-fly and matched against stored vectors using cosine similarity search (retrieving the top `k=4` most relevant passages).
6. **Augmented Prompt Generation**: Retrieved chunks are combined into a strict custom prompt template alongside conversation history.
7. **LLM Generation**: Google Gemini (`gemini-flash-latest`) generates a concise answer strictly bounded by the retrieved context.

---

## 🛠️ Technology Stack

- **Frontend & App Framework**: [Streamlit](https://streamlit.io/)
- **Orchestration & RAG Chains**: [LangChain](https://www.langchain.com/), `langchain-classic`, `langchain-community`
- **LLM Provider**: [Google Generative AI](https://ai.google.dev/) (`gemini-flash-latest`)
- **Embedding Model**: [Hugging Face Transformers](https://huggingface.co/) (`paraphrase-MiniLM-L3-v2` via `langchain-huggingface`)
- **Vector Database**: [ChromaDB](https://www.trychroma.com/) (`langchain-chroma`)
- **Document Parsers**: `PyPDF2`, `pdfplumber`, `python-docx`, `pandas`, `CSVLoader`, `TextLoader`
- **Environment Management**: `python-dotenv`

---

## 📁 Repository Structure

```text
rag-chatbot-project/
│
├── app.py                  # Main Streamlit UI application & state management
├── requirements.txt        # Reproducible Python dependencies
├── README.md               # Portfolio documentation
├── .env.example            # Template for environment variables
├── .gitignore              # Git ignore rules for secrets, caches, and data
├── LICENSE                 # Open-source MIT License
│
├── utils/                  # Core RAG Modular Codebase
│   ├── __init__.py         # Package initializer
│   ├── ingestion.py        # Document parsing (PDF, DOCX, CSV, TXT)
│   ├── vectorstore.py      # Embedding generation & Chroma vector store creation
│   └── rag_chain.py        # LangChain RAG pipeline & LLM setup
│
├── data/                   # Target directory for uploaded files (.gitkeep)
│
└── assets/                 # Static documentation assets
    └── screenshots/        # Application UI screenshots
```

---

## ⚡ Quick Start & Setup Instructions

### Prerequisites
- **Python 3.10+** installed.
- A **Google Gemini API Key** (Free tier available at [Google AI Studio](https://aistudio.google.com/)).

### 1. Clone the Repository
```bash
git clone https://github.com/rakesh-anbu/ai-buddy-rag-chatbot.git
cd ai-buddy-rag-chatbot
```

### 2. Create and Activate Virtual Environment
**On Windows (PowerShell / CMD):**
```bash
python -m venv venv
.\venv\Scripts\activate
```

**On macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to create a `.env` file:
```bash
cp .env.example .env
```
Open `.env` and add your Google Gemini API key:
```env
GOOGLE_API_KEY=your_actual_gemini_api_key_here
```

### 5. Run the Application
```bash
streamlit run app.py
```
The application will open automatically in your browser at `http://localhost:8501`.

---

## 🖼️ Application Preview

*(Add your application screenshots in `assets/screenshots/`)*

| Landing Page & Knowledge Base Upload | Interactive Q&A with Source Citations |
| :---: | :---: |
| ![Landing Page](assets/screenshots/home.png) | ![Chat Interface](assets/screenshots/chat.png) |

---

## 💡 Example Queries

Once you upload your documents, try asking:
- *"Summarize the core findings and conclusion of the uploaded report."*
- *"What are the top 5 key takeaways from chapter 2?"*
- *"List all action items, dates, or financial estimates mentioned in the document."*
- *"Explain the methodology described in section 3 in simple terms."*

---

## 🧠 Engineering & Technical Decisions

1. **In-Memory VectorDB (Chroma)**: Designed as an isolated in-memory vector database to prevent index dimension mismatches across distinct document sessions and avoid local SQLite file lock overhead.
2. **Pre-Warmed Embeddings**: Pre-loads `paraphrase-MiniLM-L3-v2` into session memory upon app launch, eliminating model loading latency during active document processing.
3. **Dual PDF Extraction Engine**: Employs `PyPDF2` as a fast primary text reader, gracefully failing over to `pdfplumber` if layout formatting or fonts require deeper extraction.
4. **Strict Grounding Prompt**: Instructs the LLM to decline answering if required information is absent from retrieved context, preventing hallucinated answers.

---

## ⚠️ Known Limitations

- **Scanned Image PDFs**: Does not currently include OCR (`tesseract`). PDFs containing only image scans require OCR pre-processing.
- **Large Document Processing Overhead**: Text chunking and embedding CPU inference time scales with the total page count of uploaded files.
- **In-Memory Persistence**: Reloading the browser session clears the vector database state; documents must be re-processed on session reset.

---

## 🔮 Future Roadmap

- [ ] **Hybrid Search & Reranking**: Integrate BM25 keyword search alongside dense vector embeddings with Cross-Encoder reranking (`CohereRerank` or `bge-reranker`).
- [ ] **RAG Triad Evaluation**: Incorporate `TruLens` or `Ragas` to measure Context Relevance, Groundedness, and Answer Relevance.
- [ ] **Persistent Vector Storage & Multi-Tenancy**: Add Chroma/Pinecone persistence linked to user authentication sessions.
- [ ] **Containerization & Deployment**: Dockerize the application and deploy to Streamlit Community Cloud or AWS ECS.

---

## 📜 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.

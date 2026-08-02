from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from typing import List


# Module-level singleton — loaded once, reused every call
_embeddings = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="paraphrase-MiniLM-L3-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 64}
        )
    return _embeddings


def build_vectorstore(documents: List[Document]):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=6000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text found in the uploaded documents. Make sure the PDF has selectable text.")

    embeddings = get_embeddings()

    # Use in-memory Chroma — no disk persistence, no dimension conflicts
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    return vectordb

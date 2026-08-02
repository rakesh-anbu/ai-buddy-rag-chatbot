import os
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, CSVLoader
import pdfplumber
from docx import Document as DocxDocument


import PyPDF2


def load_pdf(file_path: str) -> List[Document]:
    docs = []
    try:
        reader = PyPDF2.PdfReader(file_path)
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source": os.path.basename(file_path), "page": i}
                ))
    except Exception:
        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if text:
                    docs.append(Document(
                        page_content=text,
                        metadata={"source": os.path.basename(file_path), "page": i}
                    ))
    return docs


def load_docx(file_path: str) -> List[Document]:
    docs = []
    doc = DocxDocument(file_path)
    for i, para in enumerate(doc.paragraphs, start=1):
        if para.text.strip():
            docs.append(Document(
                page_content=para.text,
                metadata={"source": os.path.basename(file_path), "page": i}
            ))
    return docs


def load_csv(file_path: str) -> List[Document]:
    loader = CSVLoader(file_path=file_path)
    return loader.load()


def load_txt(file_path: str) -> List[Document]:
    loader = TextLoader(file_path=file_path, encoding="utf-8")
    return loader.load()


def load_documents(file_paths: List[str]) -> List[Document]:
    all_docs = []
    for fp in file_paths:
        ext = os.path.splitext(fp)[1].lower()
        if ext == ".pdf":
            all_docs.extend(load_pdf(fp))
        elif ext == ".docx":
            all_docs.extend(load_docx(fp))
        elif ext == ".csv":
            all_docs.extend(load_csv(fp))
        elif ext == ".txt":
            all_docs.extend(load_txt(fp))
        else:
            continue
    return all_docs

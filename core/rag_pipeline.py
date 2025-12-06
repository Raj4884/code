import os
from typing import List, Tuple
from dataclasses import dataclass

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


@dataclass
class RAGConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 150
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    index_path: str = os.getenv("INDEX_PATH", "data/index/faiss")


def load_pdfs(paths: List[str]) -> List:
    docs = []
    for p in paths:
        loader = PyPDFLoader(p)
        docs.extend(loader.load())
    return docs


def chunk_documents(docs: List, cfg: RAGConfig) -> List:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap, separators=["\n\n", "\n", ". ", " "]
    )
    return splitter.split_documents(docs)


def build_or_load_vectorstore(chunks: List, cfg: RAGConfig) -> FAISS:
    os.makedirs(os.path.dirname(cfg.index_path), exist_ok=True)
    embeddings = HuggingFaceEmbeddings(model_name=cfg.embedding_model)

    if os.path.exists(cfg.index_path):
        vs = FAISS.load_local(cfg.index_path, embeddings, allow_dangerous_deserialization=True)
    else:
        vs = FAISS.from_documents(chunks, embeddings)
        vs.save_local(cfg.index_path)
    return vs


def get_retriever(vs: FAISS, k: int = 5):
    return vs.as_retriever(search_kwargs={"k": k})
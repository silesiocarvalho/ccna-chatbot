"""
Ingests CCNA PDF documents into the ChromaDB vector store.
Run this script once before starting the chatbot, and re-run
whenever you add new PDFs to the data/ folder.
"""

import os
import sys
import shutil

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from uuid import uuid4

import config

load_dotenv()


def check_data_folder():
    if not os.path.exists(config.DATA_PATH):
        os.makedirs(config.DATA_PATH)
        print(f"[ERROR] Created '{config.DATA_PATH}/' folder — please add your CCNA PDFs and run again.")
        sys.exit(1)

    pdfs = [f for f in os.listdir(config.DATA_PATH) if f.endswith(".pdf")]
    if not pdfs:
        print(f"[ERROR] No PDF files found in '{config.DATA_PATH}/'. Please add your CCNA PDFs.")
        sys.exit(1)

    print(f"[INFO] Found {len(pdfs)} PDF(s): {', '.join(pdfs)}")
    return pdfs


def load_documents():
    print("[INFO] Loading PDF documents...")
    loader = PyPDFDirectoryLoader(config.DATA_PATH)
    documents = loader.load()
    print(f"[INFO] Loaded {len(documents)} pages.")
    return documents


def split_documents(documents):
    print("[INFO] Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"[INFO] Created {len(chunks)} chunks.")
    return chunks


def build_vector_store(chunks):
    print("[INFO] Loading embedding model (first run downloads ~90MB)...")
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

    if os.path.exists(config.CHROMA_PATH):
        print("[INFO] Removing existing vector store to rebuild fresh...")
        shutil.rmtree(config.CHROMA_PATH)

    print("[INFO] Building vector store — this may take a few minutes...")
    vector_store = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PATH,
    )

    uuids = [str(uuid4()) for _ in range(len(chunks))]
    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        batch_ids = uuids[i:i + batch_size]
        vector_store.add_documents(documents=batch, ids=batch_ids)
        print(f"[INFO] Indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...")

    print(f"[SUCCESS] Vector store saved to '{config.CHROMA_PATH}/'.")


def main():
    print("=" * 50)
    print("  CCNA Chatbot — Document Ingestion")
    print("=" * 50)
    check_data_folder()
    documents = load_documents()
    chunks = split_documents(documents)
    build_vector_store(chunks)
    print("\n[DONE] Ingestion complete. You can now run: python app.py")


if __name__ == "__main__":
    main()

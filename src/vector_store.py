import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from typing import List
from langchain_core.documents import Document

# Use a common local embedding model to avoid needing API keys by default
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PERSIST_DIRECTORY = "./chroma_db"

def get_embedding_function():
    """Initializes and returns the embedding model."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

def get_vector_store(embedding_function=None, persist_directory: str = PERSIST_DIRECTORY):
    """Gets the existing vector store or initializes an empty one."""
    if embedding_function is None:
        embedding_function = get_embedding_function()
        
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_function
    )

def store_chunks_in_vector_db(chunks: List[Document], persist_directory: str = PERSIST_DIRECTORY):
    """Stores document chunks into the vector database (ChromaDB)."""
    embedding_function = get_embedding_function()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_function,
        persist_directory=persist_directory
    )
    vector_store.persist()
    return vector_store

from typing import List
from langchain_core.documents import Document
from .vector_store import get_vector_store

def retrieve_top_k(question: str, top_k: int = 3) -> List[Document]:
    """
    Retrieves the Top-K relevant chunks for a given question.
    """
    vector_store = get_vector_store()
    
    # Perform similarity search
    retrieved_docs = vector_store.similarity_search(question, k=top_k)
    return retrieved_docs

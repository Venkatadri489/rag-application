import os
import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DataFrameLoader

def load_ground_truth_dataset(filepath: str):
    """Loads the ground truth dataset (e.g., CSV with question and ground_truth columns)."""
    if not os.path.exists(filepath):
        # Return a dummy dataset if not found for testing purposes
        data = {
            "question": ["What is RAG?", "How does an embedding work?"],
            "ground_truth": ["RAG stands for Retrieval-Augmented Generation.", "Embeddings are vector representations of text."],
            "context": ["RAG is a technique that enhances language models by retrieving relevant information from a database. RAG stands for Retrieval-Augmented Generation.", "Embeddings are continuous vector representations of text that capture semantic meaning."]
        }
        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)
        return df
    
    return pd.read_csv(filepath)

def clean_and_preprocess(text: str) -> str:
    """Basic text cleaning."""
    if not isinstance(text, str):
        return ""
    # Remove extra whitespaces
    return " ".join(text.split())

def load_documents_and_chunk(df: pd.DataFrame, content_column: str = "context", chunk_size: int = 500, chunk_overlap: int = 50):
    """Splits documents into chunks."""
    # Apply cleaning
    df[content_column] = df[content_column].apply(clean_and_preprocess)
    
    # Load into Langchain Document objects
    loader = DataFrameLoader(df, page_content_column=content_column)
    documents = loader.load()
    
    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    
    chunks = text_splitter.split_documents(documents)
    return chunks

if __name__ == "__main__":
    df = load_ground_truth_dataset("data/dataset.csv")
    chunks = load_documents_and_chunk(df)
    print(f"Created {len(chunks)} chunks.")

import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from src.retrieval import retrieve_top_k
from src.generation import generate_answer
from src.evaluation import compute_evaluation_metrics
from src.data_processing import load_ground_truth_dataset, load_documents_and_chunk
from src.vector_store import store_chunks_in_vector_db

app = FastAPI(title="RAG System API")

# Simple in-memory history storage
chat_history = []

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    question: str
    answer: str
    context: List[str]

class EvaluateResponse(BaseModel):
    results: dict

@app.on_event("startup")
async def startup_event():
    # Automatically ingest initial data on startup to have something in the VectorDB
    print("Ingesting initial dataset...")
    df = load_ground_truth_dataset("data/dataset.csv")
    if not df.empty:
        chunks = load_documents_and_chunk(df)
        store_chunks_in_vector_db(chunks)
        print(f"Ingested {len(chunks)} chunks into vector store.")
    else:
        print("No dataset found.")

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        # Retrieve Top-K context chunks
        retrieved_docs = retrieve_top_k(request.question, top_k=3)
        context_texts = [doc.page_content for doc in retrieved_docs]
        
        # Combine contexts
        context_str = "\n\n".join(context_texts)
        
        # Generate Answer
        answer = generate_answer(request.question, context_str)
        
        response = ChatResponse(
            question=request.question,
            answer=answer,
            context=context_texts
        )
        
        # Store in history
        chat_history.append(response.dict())
        
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/evaluate", response_model=EvaluateResponse)
async def evaluate():
    try:
        # Load ground truth data
        df = load_ground_truth_dataset("data/dataset.csv")
        
        questions = []
        ground_truths = []
        answers = []
        contexts = []
        
        for _, row in df.iterrows():
            question = row.get("question")
            gt = row.get("ground_truth")
            
            if pd.isna(question) or pd.isna(gt):
                continue
                
            # Retrieve
            docs = retrieve_top_k(question, top_k=2)
            ctx = [doc.page_content for doc in docs]
            ctx_str = "\n".join(ctx)
            
            # Generate
            ans = generate_answer(question, ctx_str)
            
            questions.append(question)
            ground_truths.append([gt])  # Ragas expects ground_truth as a list of strings
            answers.append(ans)
            contexts.append(ctx)
            
        # Compute metrics
        results = compute_evaluation_metrics(questions, ground_truths, answers, contexts)
        
        return EvaluateResponse(results={"metrics": results})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history")
async def get_history():
    return {"history": chat_history}

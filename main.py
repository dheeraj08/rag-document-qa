from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ingest import ingest_documents
from rag import load_rag_chain

app = FastAPI(title="Document Q&A RAG API")

rag_chain = None

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    question: str
    answer: str

@app.post("/ingest")
def ingest():
    try:
        ingest_documents()
        return {"status": "success", "message": "Documents ingested successfully!"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    global rag_chain
    try:
        if rag_chain is None:
            rag_chain = load_rag_chain()
        answer = rag_chain.invoke(request.question)
        return QueryResponse(question=request.question, answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok"}

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_engine import get_financial_answer
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="AI Financial Analyst API", description="API lokal untuk RAG Analisis Dokumen Keuangan")

# CORS diaktifkan penuh agar index.html yang dibuka dari file:// bisa mengakses API lokal ini
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Menyesuaikan nama variabel dengan payload fetch di index.html (biasanya menggunakan 'query')
class QueryRequest(BaseModel):
    query: str

@app.post("/api/analyze")
async def analyze_document(req: QueryRequest):
    try:
        # Validasi input kosong
        if not req.query.strip():
            raise HTTPException(status_code=400, detail="Pertanyaan tidak boleh kosong.")
            
        # Memanggil mesin RAG dari rag_engine.py
        answer = get_financial_answer(req.query)
        
        # Mengembalikan response dalam format JSON yang sederhana agar mudah dibaca oleh frontend
        return {
            "answer": answer
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Blok ini memungkinkan Anda menjalankan server langsung dengan perintah: python main.py
if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
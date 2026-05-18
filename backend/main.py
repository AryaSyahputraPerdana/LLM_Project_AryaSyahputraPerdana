import os
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from backend.rag_engine import get_financial_answer

app = FastAPI(title="AI Financial Analyst Server")

# Mengaktifkan CORS agar aplikasi bisa diuji secara lokal dengan fleksibel
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Menentukan jalur (path) absolute untuk folder frontend
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

# Endpoint API untuk Analisis Dokumen
@app.post("/api/analyze")
async def analyze_financials(request: Request):
    data = await request.json()
    query = data.get("query")
    if not query:
        return {"error": "Pertanyaan tidak boleh kosong."}
    
    # Memanggil mesin RAG untuk mendapatkan jawaban
    answer = get_financial_answer(query)
    return {"answer": answer}

# Melayani File Statis Frontend (index.html) pada rute utama "/"
@app.get("/")
async def serve_frontend():
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"error": "Frontend index.html tidak ditemukan di server."}
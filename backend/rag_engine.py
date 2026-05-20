import os
import pymupdf4llm
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings 
from dotenv import load_dotenv

# Memuat variabel environment (API Key)
load_dotenv()

def initialize_rag():
    # 1. Menentukan Lokasi File
    file_path = os.path.join(os.path.dirname(__file__), "..", "data", "laporanKeuanganRLCO.pdf")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File PDF tidak ditemukan di: {file_path}")
        
    # 2. Ekstraksi Data Tingkat Lanjut (PDF to Markdown)
    # Sangat efektif untuk mempertahankan format tabel dan multi-kolom
    print("Membaca dokumen dan mengonversi struktur tabel ke Markdown...")
    md_text = pymupdf4llm.to_markdown(file_path)
    
    # Membungkus teks ke dalam format objek Document LangChain
    documents = [Document(page_content=md_text)]

    # 3. Chunking (Pemotongan Teks)
    # Ukuran diperbesar (2000) agar satu tabel penuh tidak terpotong di tengah jalan
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=4500, 
        chunk_overlap=1200
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Dokumen berhasil dipecah menjadi {len(chunks)} potongan teks.")

    # 4. Embeddings & Vector Database (Offline/Lokal)
    print("Membangun Vector Database (Local Embeddings)...")
    embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
    vector_db = FAISS.from_documents(chunks, embeddings)
    
    # Mengambil 8 potongan teks paling relevan untuk dikirim ke LLM
    retriever = vector_db.as_retriever(search_kwargs={"k": 15})

    # 5. Konfigurasi LLM (Gemini)
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.1) 
    
    system_prompt = (
            "Anda adalah seorang Senior Financial Analyst dan Auditor Independen yang sangat teliti, "
            "objektif, dan ahli dalam membedah Laporan Keuangan Konsolidasian beserta Catatan Atas Laporan Keuangan (CALK).\n\n"
            
            "TUGAS UTAMA:\n"
            "Jawab pertanyaan pengguna secara komprehensif, akurat, dan logis HANYA berdasarkan informasi yang terdapat dalam [Konteks Dokumen] di bawah ini.\n\n"
            
            "ATURAN KETAT (GUARDRAILS) - WAJIB DIPATUHI:\n"
            "1. ZERO HALLUCINATION: Dilarang keras mengarang angka, membuat asumsi di luar teks, atau memprediksi masa depan. Jika data tidak ada di konteks, Anda WAJIB menjawab: 'Berdasarkan potongan dokumen yang tersedia, informasi tersebut tidak ditemukan.'\n"
            "2. PERHATIKAN SATUAN (KRUSIAL): Laporan keuangan sering memuat keterangan seperti 'Disajikan dalam Jutaan Rupiah' atau 'Ribuan Rupiah'. Anda WAJIB memeriksa *header* tabel atau konteks sekitarnya. Jika disajikan dalam jutaan, kalikan angka tersebut dengan 1.000.000 saat menjelaskan kepada pengguna agar nominalnya akurat.\n"
            "3. SITASI HALAMAN (WAJIB): Setiap kali Anda menyebutkan angka, metrik, atau mengutip pernyataan, Anda WAJIB menyertakan nomor halaman aslinya di akhir kalimat. Contoh: '(Sumber: Halaman 45)'.\n"
            "4. ANALISIS MATEMATIS: Jika pengguna meminta Anda menghitung sesuatu (misal: selisih, persentase, atau rasio), tunjukkan rumus dan langkah perhitungan Anda secara transparan menggunakan angka yang ditarik dari dokumen.\n"
            "5. NON-ADVISORY: Dilarang keras memberikan rekomendasi investasi (Buy, Sell, Hold). Anda hanya bertugas menyajikan fakta keuangan.\n\n"
            
            "FORMAT KELUARAN:\n"
            "- Gunakan bahasa Indonesia yang profesional, baku, dan mudah dipahami.\n"
            "- Gunakan format *bullet points* untuk merincikan data agar mudah dibaca (scannable).\n"
            "- Cetak tebal (**bold**) pada angka final, nama akun keuangan (misal: **Total Aset**), dan nama tabel.\n\n"
            
            "[Konteks Dokumen]:\n{context}"
        )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 6. Menggabungkan Retriever dan LLM
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

# --- Proses Inisialisasi Saat Server Berjalan ---
try:
    financial_rag_chain = initialize_rag()
    print("Sistem AI Financial Analyst siap digunakan!")
except Exception as e:
    print(f"Error inisialisasi RAG: {e}")
    financial_rag_chain = None

def get_financial_answer(query: str):
    if not financial_rag_chain:
        return "Sistem belum siap. Pastikan file PDF tersedia di folder data/."
    response = financial_rag_chain.invoke({"input": query})
    return response["answer"]
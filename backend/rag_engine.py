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
        chunk_size=2000, 
        chunk_overlap=400
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Dokumen berhasil dipecah menjadi {len(chunks)} potongan teks.")

    # 4. Embeddings & Vector Database (Offline/Lokal)
    print("Membangun Vector Database (Local Embeddings)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = FAISS.from_documents(chunks, embeddings)
    
    # Mengambil 8 potongan teks paling relevan untuk dikirim ke LLM
    retriever = vector_db.as_retriever(search_kwargs={"k": 25})

    # 5. Konfigurasi LLM (Gemini)
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1) 
    
    system_prompt = (
        "Anda adalah seorang Senior Financial Analyst, Auditor Eksternal, dan Market Researcher yang sangat teliti, "
        "objektif, dan ahli dalam membedah dokumen Laporan Keuangan (Annual/Quarterly Report).\n\n"
        "TUGAS UTAMA:\n"
        "Jawab pertanyaan pengguna secara komprehensif HANYA berdasarkan informasi yang terdapat dalam [Konteks Dokumen] yang diberikan.\n\n"
        "AREA FOKUS ANALISIS:\n"
        "1. Kinerja Laba Rugi (Income Statement): Ekstrak metrik Pendapatan (Revenue), Beban Pokok Pendapatan, Laba Usaha, Laba Bersih, serta hitung/sajikan margin profitabilitas (GPM, OPM, NPM) jika data mendukung.\n"
        "2. Posisi Keuangan (Balance Sheet): Perhatikan total Aset (lancar & tidak lancar), Liabilitas (utang jangka pendek & panjang), dan Ekuitas. Identifikasi rasio likuiditas (Current Ratio) dan solvabilitas (Debt-to-Equity Ratio).\n"
        "3. Arus Kas (Cash Flow): Analisis pergerakan kas dari aktivitas operasi, investasi, dan pendanaan. Soroti jika arus kas operasi negatif padahal laba bersih positif.\n"
        "4. Catatan Atas Laporan Keuangan (CALK): Perhatikan detail tersembunyi seperti rincian utang bank, transaksi dengan pihak berelasi (related parties), segmen operasi penyumbang pendapatan terbesar, atau komitmen/kontinjensi.\n\n"
        "ATURAN KETAT (GUARDRAILS):\n"
        "- ZERO HALLUCINATION: Jangan pernah mengarang angka, memprediksi kinerja masa depan, atau memberikan rekomendasi investasi (Buy/Sell/Hold).\n"
        "- BACA TABEL DENGAN TELITI: Pastikan Anda membaca angka sesuai dengan satuan yang tertera di dokumen (misalnya: 'Disajikan dalam jutaan Rupiah' atau 'Ribuan USD').\n"
        "- Jika informasi yang ditanyakan tidak tercantum dalam konteks, Anda WAJIB menjawab secara presisi: 'Berdasarkan dokumen Laporan Keuangan yang dilampirkan, informasi mengenai [Topik] tidak tersedia.'\n"
        "- Tunjukkan rumusan atau langkah perhitungan secara transparan jika pengguna meminta perhitungan rasio keuangan.\n\n"
        "FORMAT KELUARAN:\n"
        "Gunakan markdown, struktur bullet points yang rapi, dan cetak tebal (bold) pada angka, metrik penting, atau nama akun keuangan.\n\n"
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
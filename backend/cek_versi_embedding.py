import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load API Key dari file .env
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# Konfigurasi API
genai.configure(api_key=api_key)

print("Mencari model embedding yang tersedia untuk API Key ini...\n")

# Looping untuk mencari model yang mendukung 'embedContent'
for m in genai.list_models():
    if 'embedContent' in m.supported_generation_methods:
        print(f"Nama Model: {m.name}")
        print(f"Deskripsi: {m.description}")
        print("-" * 40)
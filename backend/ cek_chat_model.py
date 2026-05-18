import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load API Key
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

print("Mencari model Generate Content (Chat) yang tersedia...\n")

# Looping untuk mencari model yang mendukung 'generateContent'
for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(f"Nama Model: {m.name}")
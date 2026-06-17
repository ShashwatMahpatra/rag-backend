import os
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
BUCKET = "rag-storage"

# Upload all PDFs
pdf_files = [f for f in os.listdir("data") if f.endswith(".pdf")]
print(f"Uploading {len(pdf_files)} PDFs...")

for pdf in pdf_files:
    path = f"data/{pdf}"
    with open(path, "rb") as f:
        content = f.read()
    try:
        supabase.storage.from_(BUCKET).remove([f"pdfs/{pdf}"])
    except:
        pass
    supabase.storage.from_(BUCKET).upload(f"pdfs/{pdf}", content)
    print(f"  Uploaded: {pdf}")

# Upload FAISS index files
print("\nUploading FAISS index...")
for fname in ["index.faiss", "index.pkl"]:
    fpath = f"faiss_index/{fname}"
    if os.path.exists(fpath):
        with open(fpath, "rb") as f:
            content = f.read()
        try:
            supabase.storage.from_(BUCKET).remove([f"faiss/{fname}"])
        except:
            pass
        supabase.storage.from_(BUCKET).upload(f"faiss/{fname}", content)
        print(f"  Uploaded: {fname}")

print("\nDone! All files in Supabase Storage.")
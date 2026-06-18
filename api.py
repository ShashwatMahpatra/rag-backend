import os
import shutil
import time
import asyncio
import gc
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from supabase import create_client
from dotenv import load_dotenv

from retriever import load_retriever, retrieve_chunks
from generator import load_generator, answer_question
from database import create_user, save_question, get_user_history, get_all_history

load_dotenv()

BUCKET = "rag-storage"
supabase_client = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

app = FastAPI(title="Research RAG API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Upload progress tracking
upload_progress = {}


def ensure_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs("faiss_index", exist_ok=True)


def download_faiss_from_supabase():
    """Download FAISS index from Supabase Storage on startup."""
    try:
        for fname in ["index.faiss", "index.pkl"]:
            data = supabase_client.storage.from_(BUCKET).download(f"faiss/{fname}")
            with open(f"faiss_index/{fname}", "wb") as f:
                f.write(data)
        print("FAISS index downloaded from Supabase Storage.")
        return True
    except Exception as e:
        print(f"No FAISS index in Supabase Storage: {e}")
        return False


def upload_faiss_to_supabase():
    """Upload FAISS index to Supabase Storage after indexing."""
    try:
        for fname in ["index.faiss", "index.pkl"]:
            fpath = f"faiss_index/{fname}"
            if os.path.exists(fpath):
                with open(fpath, "rb") as f:
                    content = f.read()
                try:
                    supabase_client.storage.from_(BUCKET).remove([f"faiss/{fname}"])
                except:
                    pass
                supabase_client.storage.from_(BUCKET).upload(f"faiss/{fname}", content)
        print("FAISS index uploaded to Supabase Storage.")
    except Exception as e:
        print(f"Failed to upload FAISS index: {e}")


def upload_pdf_to_supabase(pdf_path: str, filename: str):
    """Upload a PDF file to Supabase Storage."""
    try:
        with open(pdf_path, "rb") as f:
            content = f.read()
        try:
            supabase_client.storage.from_(BUCKET).remove([f"pdfs/{filename}"])
        except:
            pass
        supabase_client.storage.from_(BUCKET).upload(f"pdfs/{filename}", content)
        print(f"PDF uploaded to Supabase Storage: {filename}")
    except Exception as e:
        print(f"Failed to upload PDF to Supabase: {e}")


def get_all_pdfs_from_supabase():
    try:
        files = supabase_client.storage.from_(BUCKET).list(
            "pdfs",
            {"limit": 100, "offset": 0}
        )
        pdf_names = [f["name"] for f in files if f["name"].endswith(".pdf")]
        print(f"Found {len(pdf_names)} PDFs in Supabase Storage: {pdf_names}")
        return pdf_names
    except Exception as e:
        print(f"Failed to list PDFs: {e}")
        return []


def index_pdf_background(filename: str, save_path: str, upload_id: str):
    global retriever
    try:
        from langchain_community.document_loaders import PyMuPDFLoader
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS

        upload_progress[upload_id] = {"status": "loading", "progress": 5, "message": "Reading PDF..."}

        loader = PyMuPDFLoader(save_path)
        documents = loader.load()
        pages = len(documents)

        upload_progress[upload_id] = {"status": "chunking", "progress": 20, "message": f"Splitting {pages} pages..."}

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=20)
        chunks = splitter.split_documents(documents)

        upload_progress[upload_id] = {"status": "embedding", "progress": 35, "message": f"Embedding {len(chunks)} chunks..."}

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32}  # Reduced from 64
        )

        upload_progress[upload_id] = {"status": "embedding", "progress": 60, "message": "Generating vectors..."}

        # Process chunks in batches to avoid OOM
        batch_size = 100
        all_vectors = []
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            batch_vectors = FAISS.from_documents(batch, embeddings)
            all_vectors.append(batch_vectors)
            gc.collect()  # Force garbage collection after each batch
            progress = 60 + int((i / len(chunks)) * 20)
            upload_progress[upload_id] = {"status": "embedding", "progress": progress, "message": f"Processed {i+len(batch)}/{len(chunks)} chunks..."}

        # Merge all batch vectors
        upload_progress[upload_id] = {"status": "indexing", "progress": 80, "message": "Merging vectors..."}
        
        if os.path.exists("faiss_index/index.faiss"):
            existing = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            for batch_vector in all_vectors:
                existing.merge_from(batch_vector)
                gc.collect()
            existing.save_local("faiss_index")
        else:
            merged = all_vectors[0]
            for batch_vector in all_vectors[1:]:
                merged.merge_from(batch_vector)
                gc.collect()
            merged.save_local("faiss_index")

        upload_progress[upload_id] = {"status": "saving", "progress": 90, "message": "Uploading to cloud storage..."}

        upload_pdf_to_supabase(save_path, filename)
        upload_faiss_to_supabase()

        retriever = load_retriever(k=8)

        upload_progress[upload_id] = {
            "status": "complete",
            "progress": 100,
            "message": f"Done! {pages} pages, {len(chunks)} chunks indexed.",
            "pages": pages,
            "chunks": len(chunks)
        }

    except Exception as e:
        upload_progress[upload_id] = {"status": "error", "progress": 0, "message": str(e)}
        print(f"Indexing failed: {e}")


# ── Startup ───────────────────────────────────────────────────────────────────
print("Starting up...")
ensure_dirs()

print("Downloading FAISS index from Supabase...")
has_index = download_faiss_from_supabase()

print("Loading retriever...")
retriever = load_retriever(k=8)

print("Loading generator...")
generator = load_generator()
print("All systems ready!")


# ── Request models ────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str
    user_id: str
    user_name: str


class RegisterRequest(BaseModel):
    name: str


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "running", "message": "Research RAG API v3.0 is live!"}


@app.post("/register")
def register(req: RegisterRequest):
    if not req.name.strip():
        return {"error": "Name cannot be empty"}
    user = create_user(req.name.strip())
    if user:
        return {"user_id": user["id"], "name": user["name"], "message": f"Welcome {user['name']}!"}
    return {"error": "Failed to create user"}


@app.post("/ask")
def ask(req: QuestionRequest):
    if not req.question.strip():
        return {"error": "Question cannot be empty"}
    if retriever is None:
        return {"error": "No documents indexed yet. Please upload PDFs first."}

    print(f"Question: {req.question}")
    docs = retrieve_chunks(req.question, retriever)
    result = answer_question(req.question, docs, generator)

    clean_sources = [s.replace("data\\\\", "").replace("data/", "") for s in result["sources"]]

    save_question(
        user_id=req.user_id,
        user_name=req.user_name,
        question=req.question,
        answer=result["answer"],
        sources=clean_sources
    )

    return {
        "question": req.question,
        "answer": result["answer"],
        "sources": clean_sources,
        "source_details": result.get("source_details", [])
    }


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...), background_tasks: BackgroundTasks = BackgroundTasks()):
    if not file.filename.endswith(".pdf"):
        return {"error": "Only PDF files are allowed"}

    save_path = f"data/{file.filename}"
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Generate unique upload ID for progress tracking
    upload_id = f"{file.filename}_{int(time.time())}"
    upload_progress[upload_id] = {"status": "queued", "progress": 5, "message": "Upload received, starting indexing..."}

    # Run indexing in background — returns immediately
    background_tasks.add_task(index_pdf_background, file.filename, save_path, upload_id)

    return {
        "message": f"{file.filename} received. Indexing started in background.",
        "upload_id": upload_id,
        "status": "processing"
    }


@app.get("/upload-progress/{upload_id}")
def get_upload_progress(upload_id: str):
    """Poll this endpoint to get real-time indexing progress."""
    if upload_id not in upload_progress:
        return {"status": "unknown", "progress": 0, "message": "Upload ID not found"}
    return upload_progress[upload_id]


@app.get("/history/{user_id}")
def history(user_id: str):
    questions = get_user_history(user_id)
    return {"user_id": user_id, "count": len(questions), "history": questions}


@app.get("/admin/history")
def admin_history():
    all_questions = get_all_history()
    return {"count": len(all_questions), "history": all_questions}


@app.get("/list-papers")
def list_papers():
    """List papers from Supabase Storage — survives restarts."""
    papers = get_all_pdfs_from_supabase()
    return {"papers": papers, "count": len(papers)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)


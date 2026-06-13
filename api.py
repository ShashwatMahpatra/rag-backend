import os
import shutil
import time
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ingest import run_ingestion
from retriever import load_retriever, retrieve_chunks
from generator import load_generator, answer_question
from database import create_user, save_question, get_user_history, get_all_history

app = FastAPI(
    title="Research Paper Q&A API",
    description="Ask questions about your research papers using RAG",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("data", exist_ok=True)
print("Ensured data/ directory exists.")

print("Loading retriever at startup...")
try:
    retriever = load_retriever(k=8)
    if retriever is None:
        print("WARNING: No FAISS index found. Upload PDFs to get started.")
    else:
        print("Retriever loaded successfully.")
except Exception as e:
    print(f"ERROR: Failed to load retriever — {e}")
    retriever = None

print("Loading generator at startup...")
try:
    generator = load_generator()
    print("Generator loaded successfully.")
except Exception as e:
    print(f"ERROR: Failed to load generator — {e}")
    generator = None

print("Startup complete.")

class QuestionRequest(BaseModel):
    question: str
    user_id: str
    user_name: str


class RegisterRequest(BaseModel):
    name: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return {"status": "running", "message": "Research RAG API v2.0 is live!"}


@app.post("/register")
def register(req: RegisterRequest):
    if not req.name.strip():
        return {"error": "Name cannot be empty"}
    user = create_user(req.name.strip())
    if user:
        return {
            "user_id": user["id"],
            "name": user["name"],
            "message": f"Welcome {user['name']}!"
        }
    return {"error": "Failed to create user"}


@app.post("/ask")
def ask(req: QuestionRequest):
    if not req.question.strip():
        return {"error": "Question cannot be empty"}

    if retriever is None:
        return {"error": "No documents indexed yet. Please upload a PDF first."}

    if generator is None:
        return {"error": "Generator unavailable. Check GROQ_API_KEY and service connectivity."}

    print(f"Question: {req.question}")
    docs = retrieve_chunks(req.question, retriever)
    result = answer_question(req.question, docs, generator)

    clean_sources = [
        s.replace("data\\", "").replace("data/", "")
        for s in result["sources"]
    ]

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


@app.get("/history/{user_id}")
def history(user_id: str):
    questions = get_user_history(user_id)
    return {
        "user_id": user_id,
        "count": len(questions),
        "history": questions
    }


@app.get("/admin/history")
def admin_history():
    all_questions = get_all_history()
    return {"count": len(all_questions), "history": all_questions}


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    global retriever

    if not file.filename.endswith(".pdf"):
        return {"error": "Only PDF files are allowed"}

    start_time = time.time()
    save_path = f"data/{file.filename}"

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    print(f"Saved: {save_path}")

    try:
        from langchain_community.document_loaders import PyMuPDFLoader
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS

        loader = PyMuPDFLoader(save_path)
        documents = loader.load()
        print(f"Loaded {len(documents)} pages")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = splitter.split_documents(documents)
        print(f"Created {len(chunks)} chunks")

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        if os.path.exists("faiss_index"):
            existing = FAISS.load_local(
                "faiss_index",
                embeddings,
                allow_dangerous_deserialization=True
            )
            new_index = FAISS.from_documents(chunks, embeddings)
            existing.merge_from(new_index)
            existing.save_local("faiss_index")
            print("Merged with existing index")
        else:
            vectorstore = FAISS.from_documents(chunks, embeddings)
            vectorstore.save_local("faiss_index")
            print("Created new index")

        retriever = load_retriever(k=8)
        elapsed = round(time.time() - start_time, 1)
        all_pdfs = [f for f in os.listdir("data") if f.endswith(".pdf")]

        return {
            "message": f"{file.filename} uploaded and indexed successfully",
            "pages": len(documents),
            "chunks": len(chunks),
            "time_seconds": elapsed,
            "total_pdfs_indexed": len(all_pdfs),
            "status": "ready"
        }

    except Exception as e:
        print(f"Incremental index failed: {e}, falling back to full reindex")
        run_ingestion(data_dir="data", index_dir="faiss_index")
        retriever = load_retriever(k=8)
        return {
            "message": f"{file.filename} uploaded successfully",
            "status": "ready"
        }


@app.get("/list-papers")
def list_papers():
    papers = [f for f in os.listdir("data") if f.endswith(".pdf")]
    return {"papers": papers, "count": len(papers)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
# RAG Research Paper Q&A — Backend

A production-deployed Retrieval-Augmented Generation (RAG) system for semantic Q&A over research papers. Built with FastAPI, FAISS, sentence-transformers, Groq LLM, and Supabase. Deployed on Railway.

NOTE:The live app is not currently working now due to limit issues on the railway app. Will surely get it live again as soon as possible

**Live API:** `https://rag-backend-production-18a5.up.railway.app`  
**Frontend:** `https://rag-frontend-phi.vercel.app`

---

## Architecture Overview

```
User Query
    │
    ▼
React Frontend (Vercel)
    │  REST API calls
    ▼
FastAPI Backend (Railway)
    │
    ├──► Embedding (all-MiniLM-L6-v2, CPU)
    │         │
    │         ▼
    │    FAISS Index ◄──── Supabase Storage (persistent)
    │    MMR Retrieval
    │    (k=5, fetch_k=30)
    │         │
    │         ▼
    ├──► Groq API (LLM generation)
    │    openai/gpt-oss-120b
    │         │
    │         ▼
    └──► Response + Source Attribution
              │
              ▼
    Supabase PostgreSQL (history saved)
```

---

## Stack

| Layer | Technology | Reason |
|---|---|---|
| Backend framework | FastAPI | Native async, BackgroundTasks, auto OpenAPI docs |
| Vector store | FAISS (flat index) | In-process, no extra server, exact nearest-neighbor search |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 | Runs on CPU, 80MB RAM, 384-dim vectors, free |
| Retrieval strategy | MMR (Maximal Marginal Relevance) | Diverse, non-redundant chunks vs. plain top-k |
| LLM | Groq API + openai/gpt-oss-120b | ~500 tokens/sec, free tier, strong reasoning |
| PDF parsing | PyMuPDF (fitz) | Fast, accurate text extraction |
| Text splitting | LangChain RecursiveCharacterTextSplitter | Respects paragraph/sentence boundaries |
| Database | Supabase PostgreSQL | User accounts + Q&A history |
| File storage | Supabase Storage (rag-storage bucket) | Persistent PDFs + FAISS index across Railway restarts |
| Deployment | Railway | Managed Python hosting, 512MB RAM |

---

## Why These Choices

### Embedding: all-MiniLM-L6-v2
- **Why not OpenAI ada-002?** Costs money per call, adds an external dependency — if OpenAI is down, the whole system fails. MiniLM runs locally at zero cost.
- **Why not all-mpnet-base-v2?** Produces 768-dim vectors and needs 2x RAM. MiniLM was distilled to retain 95%+ of mpnet quality at half the memory footprint.
- **normalize_embeddings=True** L2-normalizes vectors so cosine similarity equals dot-product, which FAISS's inner-product index computes natively.
- **Same model for indexing AND querying** — mandatory. Vectors are only comparable within the same embedding space. Mixing models would produce meaningless similarity scores.

### FAISS
- **Why not Pinecone/Weaviate?** Managed cloud services add latency, cost, and an external dependency.
- **Why not Chroma?** Requires a separate server process.
- FAISS runs in-process, in-memory. For 17 papers (~5000 chunks), flat index exact search is under 10ms.
- **Persistence:** FAISS has no built-in persistence. Solved by serializing the index (`faiss_index/`) to Supabase Storage on every update, downloaded on startup.

### MMR Retrieval (k=5, fetch_k=30, lambda_mult=0.6)
- **Why not plain top-k?** Top-k returns the k most similar chunks — often near-duplicates from the same paragraph. MMR re-ranks to maximize both relevance and diversity.
- **MMR formula:** `score = λ · sim(chunk, query) − (1−λ) · max_sim(chunk, already_selected)`
- **fetch_k=30:** FAISS retrieves 30 candidates by cosine similarity first.
- **k=5:** MMR selects the best 5 from those 30.
- **lambda_mult=0.6:** 60% weight on relevance, 40% on diversity. At 1.0 it degrades to pure similarity; at 0.0 it's pure diversity.

### Chunking (chunk_size=800, chunk_overlap=20)
- **Why 800 chars?** One complete idea per chunk (~150 words). Too small (300) fragments reasoning; too large (1500+) blurs multiple concepts into a single embedding.
- **Why overlap=20?** Intentionally small. Large overlap creates near-duplicate embeddings, wasting FAISS space and MMR's diversity budget. 20 chars just prevents mid-sentence cuts.
- **RecursiveCharacterTextSplitter** tries `\n\n` → `\n` → space → char in priority order, respecting semantic boundaries.

### LLM: Groq + openai/gpt-oss-120b
- **Why Groq?** ~500 tokens/sec vs. ~50 tokens/sec on standard OpenAI API. For interactive Q&A, latency is UX.
- **Why not Mistral 7B?** Research paper Q&A requires multi-hop reasoning over dense scientific text. 7B models fail on this reliably.
- **Source attribution:** LLM is prompted to cite `[REF1]`, `[REF2]` inline and declare `SOURCES_USED: [REF numbers]` at the end. Backend parses this, strips inline tags, and only surfaces the cited source files to the user.

### Async Upload Pattern
- Large PDFs (100+ pages) take 60-90 seconds to chunk and embed.
- HTTP requests time out at ~30 seconds.
- `/upload-pdf` returns immediately with an `upload_id`. Background task does the actual work.
- Frontend polls `/upload-progress/{upload_id}` every 3 seconds to update a progress bar.
- States: `queued → loading → chunking → embedding → indexing → saving → complete/error`

### Incremental Indexing
- New PDF is chunked and embedded into a temporary FAISS index.
- `FAISS.merge_from()` fuses it into the main index.
- Only the new document is embedded — O(new chunks), not O(all chunks).

---

## Project Structure

```
rag-backend/
├── api.py              # FastAPI app — all endpoints
├── retriever.py        # FAISS loader + MMR retriever
├── generator.py        # Groq LLM call + source attribution
├── ingest.py           # PDF chunking + initial FAISS index build
├── database.py         # Supabase PostgreSQL (users, history)
├── requirements.txt
├── Procfile            # Railway: uvicorn api:app --host 0.0.0.0 --port $PORT
└── .gitignore          # myenv/, data/, faiss_index/ — never commit these
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| POST | `/register` | Create or fetch user by name |
| POST | `/ask` | Submit question, returns answer + sources |
| POST | `/upload-pdf` | Upload PDF, starts background indexing, returns upload_id |
| GET | `/upload-progress/{upload_id}` | Poll indexing progress |
| GET | `/list-papers` | List all indexed paper filenames |
| GET | `/history/{user_id}` | Fetch Q&A history for a user |
| GET | `/admin/history` | All Q&A history (admin) |

---

## Data Flow: Question Answering

```
1. POST /ask {user_id, question}
2. Embed question → 384-dim vector (all-MiniLM-L6-v2)
3. FAISS MMR retrieval → 5 diverse chunks from corpus
4. Build prompt: system instructions + [REF1]...[REF5] chunks + question
5. Groq API → LLM generates answer with inline [REFn] citations
6. Parse SOURCES_USED from response → filter to cited sources only
7. Strip inline [REFn] tags from answer text
8. Save to Supabase (question, answer, sources[])
9. Return: {answer, sources, source_details}
```

## Data Flow: PDF Upload

```
1. POST /upload-pdf {file, user_id}
2. Return {upload_id} immediately
3. Background task starts:
   a. Download existing FAISS index from Supabase Storage
   b. Load PDF with PyMuPDF
   c. Split into chunks (RecursiveCharacterTextSplitter)
   d. Embed all chunks (HuggingFace)
   e. Build temporary FAISS index
   f. merge_from() into main index
   g. Upload updated index + PDF to Supabase Storage
4. Progress tracked in memory dict, polled by frontend
```

---

## Environment Variables

```env
GROQ_API_KEY=          # Groq API key
SUPABASE_URL=          # Supabase project URL
SUPABASE_KEY=          # Supabase anon/service key
```

Set these in Railway → Variables before deploying.

---

## Deployment (Railway)

1. Connect GitHub repo to Railway
2. Set environment variables (above)
3. Add `Procfile`:
   ```
   web: uvicorn api:app --host 0.0.0.0 --port $PORT
   ```
4. Railway auto-deploys on every `git push`

**On first deploy:** Run `upload_to_supabase.py` once to seed Supabase Storage with existing PDFs and the initial FAISS index.

**On every restart:** `api.py` startup downloads the FAISS index from Supabase Storage automatically — no manual step needed.

---

## Key Constraints & Solutions

| Constraint | Solution |
|---|---|
| Railway ephemeral filesystem (files lost on restart) | FAISS index + PDFs stored in Supabase Storage; downloaded on startup |
| Railway 512MB RAM limit | MiniLM (~80MB) over mpnet (~160MB); no torch GPU deps |
| HTTP timeout on large PDF upload | BackgroundTasks pattern with polling endpoint |
| Duplicate chunks degrading answer quality | MMR retrieval + small overlap (20 chars) |
| LLM hallucinating sources | SOURCES_USED prompt pattern; only cited refs shown |
| Spelling correction corrupting domain terms (YOLO→solo) | Removed TextBlob from pipeline |

---

## Local Setup

```bash
# 1. Clone
git clone https://github.com/ShashwatMahapatra/rag-backend.git
cd rag-backend

# 2. Create venv (never commit this)
python -m venv myenv
source myenv/bin/activate  # Windows: myenv\Scripts\activate

# 3. Install
pip install -r requirements.txt

# 4. Set env vars
cp .env.example .env
# Fill in GROQ_API_KEY, SUPABASE_URL, SUPABASE_KEY

# 5. Build initial FAISS index (place PDFs in data/)
python ingest.py

# 6. Run
uvicorn api:app --host 0.0.0.0 --port 8000
```

**Note:** `myenv/`, `data/`, and `faiss_index/` are in `.gitignore` — never commit them. The venv alone is 1.5GB+.

import os
import glob
import sys
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def run_ingestion(data_dir="data", index_dir="faiss_index"):
    print("Starting ingestion...")

    # Find all PDFs
    pdf_files = glob.glob(f"{data_dir}/*.pdf")

    if len(pdf_files) == 0:
        print("No PDFs found in data/ folder.")
        return False

    print(f"Found {len(pdf_files)} PDF(s): {[os.path.basename(f) for f in pdf_files]}")

    # Load all PDFs
    documents = []
    for pdf in pdf_files:
        print(f"  Loading: {os.path.basename(pdf)}")
        try:
            loader = PyMuPDFLoader(pdf)
            documents.extend(loader.load())
        except Exception as e:
            print(f"  Error loading {pdf}: {e}")
            continue

    print(f"Total pages loaded: {len(documents)}")

    # Chunk documents
    print("Chunking documents...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")

    # Load embedding model
    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Build and save FAISS index
    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(index_dir)
    print(f"FAISS index saved — {len(chunks)} chunks from {len(pdf_files)} PDFs")
    return True


if __name__ == "__main__":
    # Get the directory where ingest.py lives
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    success = run_ingestion()
    if success:
        print("Ingestion complete!")
    else:
        print("Ingestion failed.")
        sys.exit(1)
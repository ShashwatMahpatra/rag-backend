import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

def load_retriever(k=5):
    print("Loading embeddings model...")
    embeddings = get_embeddings()

    if not os.path.exists("faiss_index"):
        print("No FAISS index found — starting with empty index")
        return None

    print("Loading FAISS index from disk...")
    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("FAISS index loaded successfully.")

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": 30, "lambda_mult": 0.6}
    )
    return retriever

def retrieve_chunks(question: str, retriever):
    print(f"Retrieving chunks for: '{question}'")
    docs = retriever.invoke(question)
    print(f"Retrieved {len(docs)} chunks")
    return docs
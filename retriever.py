import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

def get_embeddings():
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.getenv("OPENAI_API_KEY")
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
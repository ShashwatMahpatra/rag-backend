from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

def load_retriever(k=8):
    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print("Loading FAISS index from disk...")
    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("FAISS index loaded successfully.")

    # MMR = Maximum Marginal Relevance
    # Instead of returning the 8 most similar chunks
    # it fetches 30 candidates first, then picks 8 that are
    # both relevant AND diverse — meaning from different documents
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": 30,
            "lambda_mult": 0.6
        }
    )

    return retriever


def retrieve_chunks(question, retriever):
    print(f"\nSearching for: '{question}'")
    docs = retriever.invoke(question)

    print(f"Found {len(docs)} relevant chunks:")
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        print(f"  Chunk {i+1} — Source: {source} | Page: {page}")
        print(f"  Preview: {doc.page_content[:100]}...")

    return docs
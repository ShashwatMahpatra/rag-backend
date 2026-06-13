import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL_NAME = "llama-3.3-70b-versatile"


def load_generator():
    print("Connecting to Groq API...")
    print(f"Using model: {MODEL_NAME}")
    test = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "say ok"}],
        max_tokens=5
    )
    print("Groq API connected successfully!")
    return client


def build_prompt(question, docs):
    context_parts = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        clean_source = source.replace("data\\", "").replace("data/", "")
        context_parts.append(
            f"[REF{i+1}|{clean_source}]\n{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""You are a precise document assistant with access to multiple PDFs.

INSTRUCTIONS:
1. Answer the question clearly and completely using the provided documents
2. In your answer, cite references using [REF1], [REF2] etc. where you use information from that source
3. ONLY cite references that actually contain information used in your answer
4. If a reference is not relevant to the answer, do NOT cite it
5. After your answer, on a new line write "SOURCES_USED:" followed by comma-separated ref numbers you actually used
   Example: SOURCES_USED: REF1, REF3
6. Do not include chunk numbers or technical details in your answer text
7. Write naturally — no brackets with chunk info visible to the user

Documents:
{context}

Question: {question}

Answer:"""

    return prompt


def answer_question(question, docs, generator):
    print(f"\nGenerating answer for: '{question}'")

    prompt = build_prompt(question, docs)

    system_message = """You are a precise document assistant. 
Answer questions clearly from provided documents.
Always cite which references you actually used with [REF1], [REF2] etc.
Never cite sources that are not relevant to the answer.
After your answer write SOURCES_USED: with only the refs you actually used."""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ],
        max_tokens=512,
        temperature=0.1
    )

    full_response = response.choices[0].message.content.strip()

    # Split answer from sources used
    if "SOURCES_USED:" in full_response:
        parts = full_response.split("SOURCES_USED:")
        answer_text = parts[0].strip()
        sources_used_str = parts[1].strip()

        # Parse which refs were actually used
        used_refs = []
        for i in range(len(docs)):
            if f"REF{i+1}" in sources_used_str:
                used_refs.append(i)
    else:
        answer_text = full_response
        used_refs = list(range(len(docs)))

    # Clean up inline ref citations from answer text
    import re
    clean_answer = re.sub(r'\[REF\d+\]', '', answer_text).strip()

    # Build source details only for used refs
    source_details = []
    for i in used_refs:
        if i < len(docs):
            doc = docs[i]
            source = doc.metadata.get("source", "unknown")
            clean_source = source.replace("data\\", "").replace("data/", "")
            page = doc.metadata.get("page", "?")
            # Get first 100 chars of chunk as preview
            preview = doc.page_content[:100].replace('\n', ' ').strip()
            source_details.append({
                "file": clean_source,
                "page": page,
                "preview": preview
            })

    # Get unique source filenames for backward compatibility
    seen = set()
    unique_sources = []
    for s in source_details:
        if s["file"] not in seen:
            seen.add(s["file"])
            unique_sources.append(s["file"])

    return {
        "answer": clean_answer,
        "sources": unique_sources,
        "source_details": source_details
    }


if __name__ == "__main__":
    from retriever import load_retriever, retrieve_chunks

    retriever = load_retriever(k=8)
    generator = load_generator()

    question = "What is domain adaptation and why is it useful?"
    docs = retrieve_chunks(question, retriever)
    result = answer_question(question, docs, generator)

    print("\n" + "="*50)
    print("QUESTION:", question)
    print("="*50)
    print("ANSWER:", result["answer"])
    print("="*50)
    print("SOURCE DETAILS:")
    for s in result["source_details"]:
        print(f"  {s['file']} | Page {s['page']} | {s['preview']}")
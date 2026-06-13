import gradio as gr
import requests

API_URL = "http://localhost:8000"

def ask_question(question):
    if not question.strip():
        return "Please enter a question.", ""
    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={"question": question},
            timeout=60
        )
        if response.status_code == 200:
            data = response.json()
            answer = data["answer"]
            sources = data.get("sources", [])
            if sources:
                sources_text = "📄 Sources:\n" + "\n".join([f"  • {s}" for s in sources])
            else:
                sources_text = "No sources found."
            return answer, sources_text
        else:
            return f"API Error: {response.status_code}", ""
    except requests.exceptions.ConnectionError:
        return "Cannot connect to API. Make sure api.py is running!", ""
    except Exception as e:
        return f"Error: {str(e)}", ""

def upload_paper(file):
    if file is None:
        return "Please select a PDF file."
    try:
        with open(file.name, "rb") as f:
            response = requests.post(
                f"{API_URL}/upload-pdf",
                files={"file": (file.name.split("\\")[-1].split("/")[-1], f, "application/pdf")},
                timeout=120
            )
        if response.status_code == 200:
            data = response.json()
            return f"✅ {data['message']}"
        else:
            return f"Upload failed: {response.status_code}"
    except requests.exceptions.ConnectionError:
        return "Cannot connect to API. Make sure api.py is running!"
    except Exception as e:
        return f"Error: {str(e)}"

def list_papers():
    try:
        response = requests.get(f"{API_URL}/list-papers", timeout=10)
        if response.status_code == 200:
            data = response.json()
            papers = data["papers"]
            if papers:
                return f"📚 {data['count']} paper(s) indexed:\n" + "\n".join([f"  • {p}" for p in papers])
            else:
                return "No papers indexed yet. Upload some PDFs!"
        else:
            return f"Error: {response.status_code}"
    except Exception as e:
        return f"Error: {str(e)}"

with gr.Blocks(title="Research Paper Q&A", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # Research Paper Q&A System
    ### Ask questions about your documents — the AI searches everything automatically
    Built with RAG | LangChain + FAISS + Groq (llama-3.3-70b)
    """)

    with gr.Tab("Ask a Question"):
        gr.Markdown("### Just ask — no need to specify which document!")

        question_input = gr.Textbox(
            label="Your Question",
            placeholder="e.g. What are Shashwat's skills? What is domain adaptation?",
            lines=2
        )

        ask_btn = gr.Button("Ask", variant="primary", size="lg")

        with gr.Row():
            answer_output = gr.Textbox(
                label="Answer",
                lines=8,
                interactive=False
            )
            sources_output = gr.Textbox(
                label="Sources",
                lines=8,
                interactive=False
            )

        gr.Examples(
            examples=[
                ["What are the main topics covered across all documents?"],
                ["What skills and experience does the candidate have?"],
                ["What is domain adaptation and how does it work?"],
                ["What does the cover letter say about the applicant?"],
                ["Summarize the key findings from the research papers"],
            ],
            inputs=question_input
        )

        ask_btn.click(
            fn=ask_question,
            inputs=question_input,
            outputs=[answer_output, sources_output]
        )

        question_input.submit(
            fn=ask_question,
            inputs=question_input,
            outputs=[answer_output, sources_output]
        )

    with gr.Tab("Upload New Paper"):
        gr.Markdown("### Add a new PDF — it gets indexed automatically")

        file_input = gr.File(
            label="Select PDF",
            file_types=[".pdf"]
        )

        upload_btn = gr.Button("Upload & Index", variant="primary")
        upload_status = gr.Textbox(label="Status", interactive=False)

        upload_btn.click(
            fn=upload_paper,
            inputs=file_input,
            outputs=upload_status
        )

    with gr.Tab("View Indexed Papers"):
        gr.Markdown("### All documents currently searchable")

        refresh_btn = gr.Button("Refresh List", variant="secondary")
        papers_output = gr.Textbox(
            label="Indexed Papers",
            lines=10,
            interactive=False
        )

        refresh_btn.click(
            fn=list_papers,
            inputs=None,
            outputs=papers_output
        )

        demo.load(fn=list_papers, outputs=papers_output)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True
    )
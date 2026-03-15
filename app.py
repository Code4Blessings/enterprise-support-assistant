from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent
_ENV_PATH = _PROJECT_ROOT / ".env"
load_dotenv(_ENV_PATH, override=True)

import gradio as gr
from config import COMPANY_CONFIG
from security import SECURITY_INFO
from ingest import load_documents, chunk_text
from rag_engine import index_chunks, query_docs, generate_answer


docs = load_documents()
chunks = chunk_text(docs)
index_chunks(chunks)


def chat(question, role):

    role_prompt = COMPANY_CONFIG["role_modes"][role]

    context = query_docs(question)

    answer = generate_answer(question, context, role_prompt)

    sources = "\n\n".join(context)

    return f"{answer}\n\n---\nSources:\n{sources}"


with gr.Blocks() as demo:

    gr.Markdown(f"# {COMPANY_CONFIG['assistant_name']}")

    gr.Markdown(f"### Company: {COMPANY_CONFIG['company_name']}")

    role = gr.Dropdown(
        choices=list(COMPANY_CONFIG["role_modes"].keys()),
        value="Customer Support",
        label="Assistant Mode"
    )

    question = gr.Textbox(label="Ask a question")

    output = gr.Markdown()

    ask = gr.Button("Ask")

    ask.click(chat, inputs=[question, role], outputs=output)

    with gr.Accordion("Security & Trust Overview", open=False):

        for item in SECURITY_INFO["security_principles"]:
            gr.Markdown(f"- {item}")

demo.launch()
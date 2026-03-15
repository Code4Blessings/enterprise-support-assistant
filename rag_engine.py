import os
from pathlib import Path

import chromadb
from dotenv import dotenv_values
from openai import OpenAI
from sentence_transformers import SentenceTransformer

_PROJECT_ROOT = Path(__file__).resolve().parent
_ENV_PATH = _PROJECT_ROOT / ".env"

env_from_file = dotenv_values(_ENV_PATH)
key_from_file = (env_from_file.get("OPENAI_API_KEY") or "").strip()
key_from_environ = os.getenv("OPENAI_API_KEY")

api_key = key_from_file or key_from_environ
key_source = ".env" if key_from_file else "os.environ"

print(f"Using .env file: {_ENV_PATH}")
print(f".env exists: {_ENV_PATH.exists()}")
print(f"API key source: {key_source}")
if api_key:
    masked = api_key[:8] + "..." if len(api_key) > 8 else "***"
    print(f"Loaded OPENAI_API_KEY: {masked}")
else:
    raise ValueError(
        "OPENAI_API_KEY not found. Ensure your .env file exists and contains OPENAI_API_KEY=sk-..."
    )

if not api_key.startswith("sk-"):
    raise ValueError(
        "Invalid OpenAI API key loaded. Expected key starting with 'sk-' but got a different value source."
    )

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.Client()
collection = client.get_or_create_collection("docs")

openai_client = OpenAI(api_key=api_key, base_url="https://api.openai.com/v1")


def index_chunks(chunks):

    for i, chunk in enumerate(chunks):

        embedding = embedding_model.encode(chunk).tolist()

        collection.add(
            documents=[chunk],
            embeddings=[embedding],
            ids=[str(i)]
        )


def query_docs(question, k=3):

    q_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[q_embedding],
        n_results=k
    )

    return results["documents"][0]


def generate_answer(question, context, role_prompt):

    context_text = "\n".join(context)

    prompt = f"""
{role_prompt}

Answer the question using the documentation below.

Documentation:
{context_text}

Question:
{question}
"""

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content
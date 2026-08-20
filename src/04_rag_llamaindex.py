"""Step 4 — Auto-trace a full LlamaIndex RAG pipeline with one callback.

Registering Opik's `LlamaIndexCallbackHandler` on LlamaIndex's global
`Settings.callback_manager` instruments the entire pipeline: document
chunking, embedding calls, retrieval (with the exact chunks that were
retrieved), the final synthesized prompt, the generation step, and the token
usage / cost of each LLM call — all without touching the pipeline code.

Prerequisites:
    - OPENAI_API_KEY set in .env (LlamaIndex defaults to OpenAI for both
      embeddings and generation)
    - `opik configure` (cloud) or a self-hosted Opik instance

Run:
    python src/04_rag_llamaindex.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.callbacks import CallbackManager
from opik.integrations.llama_index import LlamaIndexCallbackHandler

load_dotenv()

os.environ.setdefault("OPIK_PROJECT_NAME", "opik-llm-observability")

# Resolve data/ relative to the repo root so the script works from anywhere.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def build_query_engine():
    """Build a vector index over data/ and return its query engine."""
    # One line of setup: every LlamaIndex operation from here on is traced.
    opik_callback_handler = LlamaIndexCallbackHandler()
    Settings.callback_manager = CallbackManager([opik_callback_handler])

    documents = SimpleDirectoryReader(str(DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    return index.as_query_engine()


def main() -> None:
    query_engine = build_query_engine()

    queries = [
        "How many inverters can the Heliodex Hub monitor, and what does a "
        "blinking amber LED mean?",
        "Walk me through connecting the hub to Wi-Fi. Which band does it use?",
    ]

    for query in queries:
        print(f"\nQ: {query}")
        response = query_engine.query(query)
        print(f"A: {response}")

    print("\nEach query above is a single trace in Opik with nested spans for")
    print("retrieval (including the retrieved chunks), the synthesized prompt,")
    print("and the LLM generation with token counts and cost.")


if __name__ == "__main__":
    main()

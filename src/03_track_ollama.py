"""Step 3 — Trace local Ollama models through the same OpenAI integration.

Ollama exposes an OpenAI-compatible API, so the exact same `track_openai`
wrapper works for fully local models: just point the OpenAI client at the
local Ollama server. No API key is needed (the placeholder "ollama" satisfies
the client), and no tokens ever leave your machine.

Prerequisites:
    - Ollama running locally (https://ollama.com)
    - `ollama pull llama3.2:1b`
    - `opik configure` (cloud) or a self-hosted Opik instance

Run:
    python src/03_track_ollama.py
"""

import os

from dotenv import load_dotenv
from openai import OpenAI
from opik.integrations.openai import track_openai

load_dotenv()

os.environ.setdefault("OPIK_PROJECT_NAME", "opik-llm-observability")

MODEL = "llama3.2:1b"


def main() -> None:
    # The base_url points at the local Ollama server; "ollama" is a dummy key.
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    client = track_openai(client)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "In one short paragraph, explain why observability "
                    "matters for LLM applications."
                ),
            }
        ],
    )

    print(response.choices[0].message.content)
    print("\nThe call above ran entirely on your machine, yet the trace")
    print("(prompt, response, latency, token usage) is in the Opik dashboard.")


if __name__ == "__main__":
    main()

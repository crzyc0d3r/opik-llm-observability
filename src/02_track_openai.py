"""Step 2 — Trace OpenAI calls (including multimodal ones) with track_openai.

Wrapping an OpenAI client with `track_openai(...)` makes every chat completion
show up as a trace in Opik, with the full prompt/response payload plus token
usage and estimated cost. This example sends a multimodal request (text plus
an image URL) to gpt-4o-mini.

Prerequisites:
    - OPENAI_API_KEY set in .env (see .env.example)
    - `opik configure` (cloud) or a self-hosted Opik instance

Run:
    python src/02_track_openai.py
"""

import os

from dotenv import load_dotenv
from openai import OpenAI
from opik.integrations.openai import track_openai

load_dotenv()

os.environ.setdefault("OPIK_PROJECT_NAME", "opik-llm-observability")

MODEL = "gpt-4o-mini"
IMAGE_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/b/bb/"
    "Solar_panels_on_a_roof.jpg/640px-Solar_panels_on_a_roof.jpg"
)


def main() -> None:
    # Any client method you call afterwards is traced automatically.
    client = track_openai(OpenAI())

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=300,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Describe what you see in this image in two "
                            "sentences, then guess how many solar panels "
                            "are visible."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": IMAGE_URL}},
                ],
            }
        ],
    )

    print(response.choices[0].message.content)
    print("\nCheck the Opik dashboard: the trace includes the full multimodal")
    print("payload, token counts, and the estimated cost of the call.")


if __name__ == "__main__":
    main()

"""Step 1 — Trace any Python function with Opik's @track decorator.

The @track decorator turns every invocation of a plain Python function into a
trace: Opik records the inputs, the output, and the duration, and sends them
to a project in the Opik dashboard. Nested @track functions show up as child
spans inside the parent trace, so you can see exactly where time is spent.

Prerequisites:
    - `opik configure` (cloud) or a self-hosted Opik instance
      (see https://github.com/comet-ml/opik)

Run:
    python src/01_track_function.py
"""

import os

from dotenv import load_dotenv
from opik import track

load_dotenv()

# All traces from this process land in this project in the Opik dashboard.
os.environ.setdefault("OPIK_PROJECT_NAME", "opik-llm-observability")


@track
def clean_text(text: str) -> str:
    """A child step: normalize whitespace and casing."""
    return " ".join(text.split()).strip().lower()


@track
def count_keywords(text: str, keywords: list) -> dict:
    """Another child step: naive keyword frequency count."""
    return {keyword: text.count(keyword) for keyword in keywords}


@track
def analyze_document(text: str) -> dict:
    """Parent function: each call produces one trace with two child spans."""
    cleaned = clean_text(text)
    counts = count_keywords(cleaned, ["solar", "hub", "inverter"])
    return {"length": len(cleaned), "keyword_counts": counts}


if __name__ == "__main__":
    sample = (
        "The Heliodex Hub monitors up to three solar inverters "
        "and keeps all solar production data stored locally."
    )
    result = analyze_document(sample)
    print("Result:", result)
    print("Open the Opik dashboard to inspect the trace (inputs, output, duration).")

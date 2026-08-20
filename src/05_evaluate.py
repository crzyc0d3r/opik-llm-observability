"""Step 5 — Close the loop: dataset + LLM-as-a-judge evaluation with Opik.

Tracing tells you what happened; evaluation tells you how good it was. This
script:

1. Loads eval/test.csv (question, answer, context) and stores it as a
   versioned dataset in Opik via `get_or_create_dataset` + `insert`.
2. Wraps the RAG query engine from step 4 in a @track-decorated application
   function, so every evaluated call is also fully traced.
3. Runs `opik.evaluation.evaluate(...)` with four LLM-as-a-judge RAG metrics —
   Hallucination, AnswerRelevance, ContextPrecision, and ContextRecall — using
   gpt-4o-mini as the judge model. Results appear as an experiment in the
   Opik dashboard, linked to the dataset and the underlying traces.

Prerequisites:
    - OPENAI_API_KEY set in .env (used by the RAG pipeline and the judge)
    - `opik configure` (cloud) or a self-hosted Opik instance

Run:
    python src/05_evaluate.py
"""

import csv
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.callbacks import CallbackManager
from opik import Opik, track
from opik.evaluation import evaluate
from opik.evaluation.metrics import (
    AnswerRelevance,
    ContextPrecision,
    ContextRecall,
    Hallucination,
)
from opik.integrations.llama_index import LlamaIndexCallbackHandler

load_dotenv()

os.environ.setdefault("OPIK_PROJECT_NAME", "opik-llm-observability")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TEST_CSV = ROOT / "eval" / "test.csv"

DATASET_NAME = "heliodex-rag-eval"
JUDGE_MODEL = "gpt-4o-mini"


def load_dataset():
    """Read eval/test.csv and upsert it as an Opik dataset."""
    with open(TEST_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    items = [
        {
            "input": row["question"],
            "expected_output": row["answer"],
            # Metrics expect context as a list of strings.
            "context": [row["context"]],
        }
        for row in rows
    ]

    client = Opik()
    dataset = client.get_or_create_dataset(
        name=DATASET_NAME,
        description="Q/A pairs grounded in the Heliodex Hub docs in data/.",
    )
    # Dataset inserts are deduplicated, so re-running the script is safe.
    dataset.insert(items)
    return dataset


def build_query_engine():
    """Same RAG pipeline as step 4, with Opik auto-tracing enabled."""
    Settings.callback_manager = CallbackManager([LlamaIndexCallbackHandler()])
    documents = SimpleDirectoryReader(str(DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    return index.as_query_engine()


# Built once in main(); the tracked application function below closes over it.
query_engine = None


@track
def my_llm_application(input: str) -> str:
    """The application under test: answer a question with the RAG pipeline."""
    response = query_engine.query(input)
    return str(response)


def evaluation_task(item: dict) -> dict:
    """Map a dataset item to the fields the scoring metrics expect."""
    return {"output": my_llm_application(item["input"])}


def main() -> None:
    global query_engine
    query_engine = build_query_engine()

    dataset = load_dataset()

    # Four LLM-as-a-judge metrics for RAG quality, all judged by gpt-4o-mini:
    # - Hallucination: is the answer grounded in the provided context?
    # - AnswerRelevance: does the answer actually address the question?
    # - ContextPrecision: how much of the retrieved context was useful?
    # - ContextRecall: did the context contain what was needed to answer?
    scoring_metrics = [
        Hallucination(model=JUDGE_MODEL),
        AnswerRelevance(model=JUDGE_MODEL),
        ContextPrecision(model=JUDGE_MODEL),
        ContextRecall(model=JUDGE_MODEL),
    ]

    evaluation = evaluate(
        dataset=dataset,
        task=evaluation_task,
        scoring_metrics=scoring_metrics,
        experiment_config={
            "judge_model": JUDGE_MODEL,
            "retriever": "VectorStoreIndex (default embeddings)",
            "dataset": DATASET_NAME,
        },
    )

    print("\nEvaluation complete. Open the experiment in the Opik dashboard")
    print("to compare per-item scores and drill into the underlying traces.")
    return evaluation


if __name__ == "__main__":
    main()

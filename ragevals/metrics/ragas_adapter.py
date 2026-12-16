"""Optional: score the same run with the official `ragas` library (LLM-as-judge).

    pip install ragas langchain-openai
    export OPENAI_API_KEY=sk-...
    python -m ragevals ragas --run reports/latest_run.json

This is optional. The offline metrics in ``ragas_style.py`` are what the dashboard and CI use.
Written against the ragas >= 0.2 API (EvaluationDataset + metric classes).
"""
from __future__ import annotations

import json
from pathlib import Path


def ragas_available() -> bool:
    try:
        import ragas  # noqa: F401
        return True
    except Exception:
        return False


def evaluate_with_ragas(run_path: str | Path, model: str = "gpt-4o-mini") -> dict:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    run = json.loads(Path(run_path).read_text())
    samples = [{
        "user_input": r["question"],
        "retrieved_contexts": [c["text"] for c in r["contexts"]],
        "response": r["answer"],
        "reference": r["reference_answer"],
    } for r in run["records"]]
    llm = LangchainLLMWrapper(ChatOpenAI(model=model, temperature=0))
    emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings())
    result = evaluate(
        EvaluationDataset.from_list(samples),
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=llm, embeddings=emb,
    )
    df = result.to_pandas()
    out = {"aggregate": {c: float(df[c].mean()) for c in df.columns if df[c].dtype.kind == "f"},
           "per_question": df.to_dict(orient="records")}
    Path(run_path).with_name("ragas_official.json").write_text(json.dumps(out, indent=2, default=str))
    return out

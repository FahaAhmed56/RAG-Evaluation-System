"""Ablation study for the extractive generator's two priors.

    python scripts/ablation_generator.py

Measures answer correctness with each prior switched on/off, on both eval sets and two
retrievers, so every design choice in the generator is backed by a measured effect.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ragevals.evaluator as E  # noqa: E402
from ragevals.data import DATA_DIR, load_eval_set  # noqa: E402
from ragevals.generator import ExtractiveGenerator  # noqa: E402

SETS = {"standard": DATA_DIR / "eval_set.jsonl", "hard": DATA_DIR / "eval_set_hard.jsonl"}
rows = []
for answer_type in (False, True):
    for consensus in (0.0, 0.15):
        E.build_generator = lambda name, texts: ExtractiveGenerator(texts, consensus_weight=consensus,
                                                                    use_answer_type=answer_type)
        row = {"answer_type_prior": answer_type, "consensus_weight": consensus}
        for set_name, path in SETS.items():
            for r in ("tfidf", "hybrid"):
                agg = E.run_evaluation(E.EvalConfig(retriever=r), items=load_eval_set(path), save=False)["aggregate"]
                row[f"{set_name}/{r}"] = round(agg["answer_correctness"], 4)
        row["mean"] = round(sum(v for k, v in row.items() if "/" in k) / 4, 4)
        rows.append(row)
        print(row)
out = Path(__file__).resolve().parent.parent / "reports" / "ablation_generator.json"
out.write_text(json.dumps(rows, indent=2))
print("saved", out)

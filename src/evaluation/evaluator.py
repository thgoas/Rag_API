from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_DEFAULT_OUTPUT_DIR = Path("data/evaluations")


@dataclass
class EvalSample:
    query: str
    generated_answer: str
    retrieved_contexts: list[str]
    expected_answer: str = ""


@dataclass
class EvalReport:
    timestamp: str
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    samples_evaluated: int

    @property
    def scores(self) -> dict[str, float]:
        return {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "context_recall": self.context_recall,
        }


class RAGEvaluator:
    def __init__(self, output_dir: str | Path = _DEFAULT_OUTPUT_DIR) -> None:
        self.output_dir = Path(output_dir)

    # ------------------------------------------------------------------ public

    def evaluate(self, samples: list[EvalSample]) -> EvalReport:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_recall, faithfulness

        dataset = Dataset.from_list(
            [
                {
                    "question": s.query,
                    "answer": s.generated_answer,
                    "contexts": s.retrieved_contexts,
                    "ground_truth": s.expected_answer,
                }
                for s in samples
            ]
        )

        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_recall],
        )

        report = EvalReport(
            timestamp=datetime.now(timezone.utc).isoformat(),
            faithfulness=float(result["faithfulness"]),
            answer_relevancy=float(result["answer_relevancy"]),
            context_recall=float(result["context_recall"]),
            samples_evaluated=len(samples),
        )

        self._save(report)
        self._print(report)
        return report

    # ----------------------------------------------------------------- private

    def _save(self, report: EvalReport) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        safe_ts = report.timestamp.replace(":", "-").replace("+", "Z")
        path = self.output_dir / f"eval_{safe_ts}.json"
        with path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "timestamp": report.timestamp,
                    "samples_evaluated": report.samples_evaluated,
                    "scores": report.scores,
                },
                fh,
                indent=2,
            )

    def _print(self, report: EvalReport) -> None:
        width = 36
        print("\n" + "=" * width)
        print("  RAG Evaluation Report")
        print("=" * width)
        print(f"  Timestamp : {report.timestamp}")
        print(f"  Samples   : {report.samples_evaluated}")
        print("-" * width)
        for metric, value in report.scores.items():
            bar = "█" * int(value * 20)
            print(f"  {metric:<22} {value:.3f}  {bar}")
        print("=" * width + "\n")

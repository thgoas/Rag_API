"""RAG Abys — interactive CLI.

Commands:
  /ingest <path>   index a document (PDF, CSV or TXT)
  /eval            run RAGAS evaluation on the session history
  /quit | /exit    exit the loop
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

from src.evaluation.evaluator import EvalSample, RAGEvaluator
from src.generation.rag_chain import RAGChain, RAGResponse
from src.indexing.bm25_store import BM25Indexer
from src.indexing.vector_store import QdrantIndexer
from src.ingestion.chunker import SemanticChunker
from src.ingestion.loader import DocumentLoader
from src.retrieval.hybrid_retriever import HybridRetriever

_DEFAULT_CONFIG = Path(__file__).parents[1] / "config" / "settings.yaml"


def _load_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@dataclass
class Turn:
    query: str
    response: RAGResponse


class RAGSession:
    def __init__(self) -> None:
        cfg = _load_config(_DEFAULT_CONFIG)
        self._top_k: int = cfg.get("retrieval", {}).get("top_k", 3)
        self._loader = DocumentLoader()
        self._chunker = SemanticChunker()
        self._qdrant = QdrantIndexer()
        self._bm25 = BM25Indexer()
        self._retriever = HybridRetriever(self._qdrant, self._bm25)
        self._chain = RAGChain()
        self._evaluator = RAGEvaluator()
        self._history: list[Turn] = []

    # ------------------------------------------------------------------ public

    def ingest(self, path: str) -> None:
        doc = self._loader.load(path)
        chunks = self._chunker.chunk(doc)
        self._qdrant.index(chunks)
        self._bm25.index(chunks)
        print(f"Indexed {len(chunks)} chunks from '{Path(path).name}'.")

    def ask(self, query: str) -> RAGResponse:
        results = self._retriever.retrieve(query, top_k=self._top_k)
        if not results:
            print("[no results retrieved — check that documents have been ingested]")
        response = self._chain.run(query, results)
        self._history.append(Turn(query=query, response=response))
        return response

    def evaluate(self) -> None:
        if not self._history:
            print("No conversation history to evaluate.")
            return

        samples = [
            EvalSample(
                query=t.query,
                generated_answer=t.response.answer,
                retrieved_contexts=[
                    r.chunk.content for r in t.response.raw_results
                ],
                expected_answer="",
            )
            for t in self._history
        ]
        self._evaluator.evaluate(samples)


# --------------------------------------------------------------------------- #
# Formatting helpers                                                           #
# --------------------------------------------------------------------------- #

def _fmt_response(response: RAGResponse) -> str:
    lines: list[str] = []
    lines.append("\n" + "─" * 60)
    lines.append(response.answer)
    if response.citations:
        lines.append("\nSources: " + " | ".join(response.citations))
    lines.append(f"Confidence: {response.confidence:.0%}")
    lines.append("─" * 60)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #

def main() -> None:
    print("RAG Abys — type your question, /ingest <path>, /eval or /quit\n")
    session = RAGSession()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit"):
            print("Bye.")
            break

        if user_input.lower() == "/eval":
            session.evaluate()
            continue

        if user_input.lower().startswith("/ingest "):
            path = user_input[len("/ingest "):].strip()
            try:
                session.ingest(path)
            except Exception as exc:
                print(f"[ingest error] {exc}")
            continue

        if user_input.startswith("/"):
            print(f"Unknown command '{user_input}'. Use /ingest <path>, /eval or /quit.")
            continue

        try:
            response = session.ask(user_input)
            print(_fmt_response(response))
        except Exception as exc:
            print(f"[error] {exc}")


if __name__ == "__main__":
    main()

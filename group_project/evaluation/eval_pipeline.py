"""
RAG Evaluation Pipeline using RAGAS.

Requirements covered:
    1. Load golden_dataset.json with 15+ Q&A pairs.
    2. Run the RAG pipeline for every question.
    3. Evaluate with 4 metrics:
       - faithfulness
       - answer_relevancy
       - context_recall
       - context_precision
    4. Compare at least 2 configs:
       - Config A: hybrid retrieval + reranking via Task 9
       - Config B: dense-only retrieval via Task 5
    5. Export a Markdown report to results.md.

Run:
    python -m group_project.evaluation.eval_pipeline

Optional quick run:
    python -m group_project.evaluation.eval_pipeline --limit 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GOLDEN_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
RESULTS_PATH = Path(__file__).parent / "results.md"

METRICS = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]


@dataclass(frozen=True)
class EvalConfig:
    name: str
    label: str
    description: str
    retriever: str
    use_reranking: bool


CONFIGS = [
    EvalConfig(
        name="hybrid_rerank",
        label="Config A (hybrid + rerank)",
        description="Task 9 retrieval pipeline: semantic + lexical + RRF/rerank + fallback, then Task 10 generation.",
        retriever="task9",
        use_reranking=True,
    ),
    EvalConfig(
        name="dense_only",
        label="Config B (dense-only)",
        description="Task 5 semantic_search only, then Task 10 generation with the same citation prompt.",
        retriever="dense_only",
        use_reranking=False,
    ),
]


def load_golden_dataset(limit: int | None = None) -> list[dict[str, Any]]:
    dataset = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    if len(dataset) < 15:
        raise ValueError(f"Golden dataset must contain at least 15 Q&A pairs, got {len(dataset)}")
    if limit:
        return dataset[:limit]
    return dataset


def _empty_result(message: str) -> dict[str, Any]:
    return {
        "answer": message,
        "sources": [],
        "retrieval_source": "none",
        "llm_provider": "none",
        "llm_model": "none",
    }


def retrieve_context(query: str, config: EvalConfig, top_k: int) -> list[dict[str, Any]]:
    if config.retriever == "task9":
        from src.task9_retrieval_pipeline import retrieve

        return retrieve(query, top_k=top_k, use_reranking=config.use_reranking)

    if config.retriever == "dense_only":
        from src.task5_semantic_search import semantic_search

        results = semantic_search(query, top_k=top_k)
        for result in results:
            result["source"] = "dense_only"
        return results

    raise ValueError(f"Unknown retriever config: {config.retriever}")


def run_rag_case(item: dict[str, Any], config: EvalConfig, top_k: int) -> dict[str, Any]:
    from src.task10_generation import generate_with_citation

    question = item["question"]
    try:
        contexts = retrieve_context(question, config, top_k=top_k)
    except Exception as exc:
        return {
            **_empty_result(f"Retrieval failed for {config.name}: {exc}"),
            "error": traceback.format_exc(limit=3),
        }

    if not contexts:
        return _empty_result("Không tìm thấy context phù hợp để trả lời câu hỏi.")

    try:
        return generate_with_citation(question, top_k=top_k, context_chunks=contexts)
    except Exception as exc:
        return {
            **_empty_result(f"Generation failed for {config.name}: {exc}"),
            "sources": contexts,
            "error": traceback.format_exc(limit=3),
        }


def build_ragas_dataset(
    golden_dataset: list[dict[str, Any]], config: EvalConfig, top_k: int
) -> tuple[Any, list[dict[str, Any]]]:
    from datasets import Dataset, Features, Sequence, Value

    rows: list[dict[str, Any]] = []
    eval_data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }

    for item in golden_dataset:
        result = run_rag_case(item, config, top_k=top_k)
        sources = result.get("sources", [])
        contexts = [str(source.get("content", "")) for source in sources if source.get("content")]

        eval_data["question"].append(item["question"])
        eval_data["answer"].append(result.get("answer", ""))
        eval_data["contexts"].append(contexts)
        eval_data["ground_truth"].append(item["expected_answer"])

        rows.append(
            {
                "id": item.get("id"),
                "category": item.get("category"),
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "expected_context": item.get("expected_context", ""),
                "expected_source": item.get("expected_source", ""),
                "answer": result.get("answer", ""),
                "contexts": contexts,
                "sources": sources,
                "retrieval_source": result.get("retrieval_source", "none"),
                "llm_provider": result.get("llm_provider", "none"),
                "llm_model": result.get("llm_model", "none"),
                "error": result.get("error", ""),
            }
        )

    features = Features({
        "question": Value("string"),
        "answer": Value("string"),
        "contexts": Sequence(Value("string")),
        "ground_truth": Value("string"),
    })

    return Dataset.from_dict(eval_data, features=features), rows


def _configure_ragas_metrics(metrics: list[Any]) -> list[Any]:
    """
    Configure RAGAS metrics with LangChain OpenAI wrappers when env is present.

    RAGAS works best with OPENAI_API_KEY for both judge LLM and embeddings.
    OpenRouter can be used for judge LLM via OPENROUTER_API_KEY, but OpenAI
    embeddings still require OPENAI_API_KEY for answer_relevancy.
    """
    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
    except Exception:
        return metrics

    llm = None
    if os.getenv("OPENAI_API_KEY"):
        llm = ChatOpenAI(
            model=os.getenv("RAGAS_LLM_MODEL", os.getenv("OPENAI_MODEL", "gpt-4o-mini")),
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    elif os.getenv("OPENROUTER_API_KEY"):
        llm = ChatOpenAI(
            model=os.getenv("RAGAS_LLM_MODEL", os.getenv("OPENROUTER_MODEL", "openrouter/auto")),
            temperature=0,
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        )

    embeddings = None
    if os.getenv("OPENAI_API_KEY"):
        embeddings = OpenAIEmbeddings(
            model=os.getenv("RAGAS_EMBEDDING_MODEL", "text-embedding-3-small"),
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    for metric in metrics:
        if llm is not None and hasattr(metric, "llm"):
            metric.llm = LangchainLLMWrapper(llm)
        if embeddings is not None and hasattr(metric, "embeddings"):
            metric.embeddings = LangchainEmbeddingsWrapper(embeddings)

    return metrics


def evaluate_with_ragas(dataset: Any) -> tuple[dict[str, float], list[dict[str, Any]]]:
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    active_metrics = [faithfulness, context_recall, context_precision]
    if os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_API_KEY") != "dummy":
        active_metrics.append(answer_relevancy)

    metrics = _configure_ragas_metrics(active_metrics)
    
    # Ragas initializes default OpenAI embeddings even if metrics don't use them.
    # Set a dummy key to prevent initialization crash if missing.
    original_key = os.getenv("OPENAI_API_KEY")
    if not original_key:
        os.environ["OPENAI_API_KEY"] = "dummy"

    try:
        result = evaluate(dataset, metrics=metrics)
    finally:
        if not original_key and "OPENAI_API_KEY" in os.environ:
            del os.environ["OPENAI_API_KEY"]

    frame = result.to_pandas()

    scores: dict[str, float] = {}
    for metric in METRICS:
        if metric in frame:
            scores[metric] = float(frame[metric].mean())

    case_scores = frame.to_dict(orient="records")
    return scores, case_scores


def run_config(
    config: EvalConfig, golden_dataset: list[dict[str, Any]], top_k: int
) -> dict[str, Any]:
    dataset, rows = build_ragas_dataset(golden_dataset, config=config, top_k=top_k)
    scores, case_scores = evaluate_with_ragas(dataset)

    for row, score_row in zip(rows, case_scores):
        row["scores"] = {metric: score_row.get(metric) for metric in METRICS}

    return {
        "config": config,
        "scores": scores,
        "rows": rows,
    }


def compare_configs(golden_dataset: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    comparison = {}
    for config in CONFIGS:
        print(f"Running {config.label}: {config.description}")
        comparison[config.name] = run_config(config, golden_dataset, top_k=top_k)
    return comparison


def _average(scores: dict[str, float]) -> float:
    values = [scores[m] for m in METRICS if m in scores]
    return sum(values) / len(values) if values else 0.0


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    if value is None:
        return "n/a"
    return str(value)


def _case_average(row: dict[str, Any]) -> float:
    scores = row.get("scores", {})
    values = [scores.get(metric) for metric in METRICS if isinstance(scores.get(metric), (int, float))]
    return sum(values) / len(values) if values else 0.0


def export_results(comparison: dict[str, Any], limit: int | None, top_k: int) -> None:
    config_a = comparison["hybrid_rerank"]
    config_b = comparison["dense_only"]
    scores_a = config_a["scores"]
    scores_b = config_b["scores"]

    worst_rows = sorted(config_a["rows"], key=_case_average)[:3]

    lines = [
        "# RAG Evaluation Results",
        "",
        "## Framework sử dụng",
        "",
        "Framework: **RAGAS**",
        "",
        f"- Generated at: {datetime.now().isoformat(timespec='seconds')}",
        f"- Dataset size: {len(config_a['rows'])} cases" + (f" (limited from full dataset)" if limit else ""),
        f"- top_k: {top_k}",
        "",
        "---",
        "",
        "## Overall Scores",
        "",
        "| Metric | Config A (hybrid + rerank) | Config B (dense-only) | Delta A-B |",
        "|--------|-----------------------------|------------------------|-----------|",
    ]

    for metric in METRICS:
        a = scores_a.get(metric)
        b = scores_b.get(metric)
        delta = a - b if isinstance(a, float) and isinstance(b, float) else None
        lines.append(f"| {metric} | {_fmt(a)} | {_fmt(b)} | {_fmt(delta)} |")

    lines.extend(
        [
            f"| **Average** | **{_average(scores_a):.3f}** | **{_average(scores_b):.3f}** | **{(_average(scores_a) - _average(scores_b)):.3f}** |",
            "",
            "---",
            "",
            "## A/B Comparison Analysis",
            "",
            "**Config A:** Task 9 retrieval pipeline gồm semantic search, lexical search, RRF/rerank và fallback, sau đó dùng Task 10 để generate answer có citation.",
            "",
            "**Config B:** Dense-only baseline dùng Task 5 `semantic_search()` để lấy context, sau đó dùng cùng Task 10 để generate answer có citation.",
            "",
            "**Kết luận:** So sánh dựa trên điểm trung bình RAGAS và bảng metric phía trên. Config có điểm average cao hơn là cấu hình retrieval/generation tốt hơn trên golden dataset hiện tại.",
            "",
            "---",
            "",
            "## Worst Performers (Bottom 3 - Config A)",
            "",
            "| # | Case ID | Question | Faithfulness | Relevance | Recall | Precision | Failure Stage | Root Cause |",
            "|---|---------|----------|--------------|-----------|--------|-----------|---------------|------------|",
        ]
    )

    for i, row in enumerate(worst_rows, 1):
        scores = row.get("scores", {})
        failure_stage = "retrieval" if not row.get("contexts") else "generation/evaluation"
        root_cause = row.get("error") or (
            "No retrieved context" if not row.get("contexts") else "Low RAGAS score; inspect context and answer."
        )
        question = row["question"].replace("|", "\\|")
        lines.append(
            f"| {i} | {row.get('id')} | {question} | {_fmt(scores.get('faithfulness'))} | "
            f"{_fmt(scores.get('answer_relevancy'))} | {_fmt(scores.get('context_recall'))} | "
            f"{_fmt(scores.get('context_precision'))} | {failure_stage} | {str(root_cause).splitlines()[0].replace('|', '/')} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Recommendations",
            "",
            "### Cải tiến 1",
            "**Action:** Hoàn thiện Task 4-9 để Config A thực sự chạy hybrid retrieval, reranking và fallback thay vì trả context rỗng.",
            "**Expected impact:** Tăng context recall và context precision.",
            "",
            "### Cải tiến 2",
            "**Action:** Chuẩn hóa metadata `source`, `type`, `chunk_index` khi indexing để citation trong Task 10 ổn định hơn.",
            "**Expected impact:** Tăng faithfulness và khả năng kiểm tra nguồn.",
            "",
            "### Cải tiến 3",
            "**Action:** Chạy lại `python -m group_project.evaluation.eval_pipeline` sau khi cập nhật dữ liệu/index và so sánh full 22 test cases.",
            "**Expected impact:** Báo cáo phản ánh đúng chất lượng pipeline thay vì trạng thái implementation tạm thời.",
            "",
        ]
    )

    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline with RAGAS.")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N cases for quick checks.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks passed to generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    golden_dataset = load_golden_dataset(limit=args.limit)
    print(f"Loaded {len(golden_dataset)} test cases from {GOLDEN_DATASET_PATH}")
    comparison = compare_configs(golden_dataset, top_k=args.top_k)
    export_results(comparison, limit=args.limit, top_k=args.top_k)
    print(f"Saved report to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

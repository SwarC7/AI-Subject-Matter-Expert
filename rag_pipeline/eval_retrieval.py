# rag_pipeline/eval_retrieval.py
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBED_MODELS, model_index_dirs

# --------- Fixed knobs (no CLI) ----------
K = 10  # evaluate @K
GRANS = ["g0128", "g0512", "g2048"]  # small, medium, large
BASE = Path(__file__).resolve().parent
EVAL_DIR = BASE / "artifacts" / "eval"
QUERIES_PATH = BASE / "eval" / "queries.jsonl"  # JSONL: {"query":"..","keywords":[..]}
MODELS_TO_EVAL = list(EMBED_MODELS.keys())      # evaluate all models you built
# -----------------------------------------


@dataclass
class EvalQuery:
    query: str
    keywords: List[str]
    meta: Dict


def load_queries(path: Path) -> List[EvalQuery]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing queries file: {path}\n"
            'Create JSONL lines like: {"query":"Where is the heart located?","keywords":["mediastinum","thoracic cavity"]}'
        )
    items: List[EvalQuery] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            items.append(
                EvalQuery(
                    query=obj["query"],
                    keywords=[k.strip() for k in obj.get("keywords", []) if k.strip()],
                    meta={k: v for k, v in obj.items() if k not in {"query", "keywords"}},
                )
            )
    if not items:
        raise ValueError("No queries found in queries.jsonl")
    return items


def contains_any_keyword(text: str, keywords: List[str]) -> bool:
    if not keywords:
        return False
    t = (text or "").lower()
    return any(k.lower() in t for k in keywords)


def dcg(relevances: List[int]) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))


def ndcg(relevances: List[int]) -> float:
    best = sorted(relevances, reverse=True)
    denom = dcg(best)
    return (dcg(relevances) / denom) if denom > 0 else 0.0


def reciprocal_rank(relevances: List[int]) -> float:
    for i, r in enumerate(relevances, start=1):
        if r > 0:
            return 1.0 / i
    return 0.0


def load_vs(model_key: str, granularity: str):
    paths = model_index_dirs(model_key)
    model_name = EMBED_MODELS[model_key]
    emb = HuggingFaceEmbeddings(model_name=model_name)
    return FAISS.load_local(
        folder_path=str(paths[granularity]),
        embeddings=emb,
        allow_dangerous_deserialization=True,
    )


def doc_meta_preview(doc) -> Dict:
    m = doc.metadata or {}
    return {
        "uid": m.get("uid", ""),
        "granularity": m.get("granularity", ""),
        "parent_uid": m.get("parent_uid", ""),
        "source": m.get("source") or m.get("title") or "",
        "filename": m.get("filename") or "",
        "chapter": m.get("chapter"),
        "subject": m.get("subject") or "",
        "doc_type": m.get("doc_type") or "",
        "export_path": m.get("export_path") or "",
        "url": m.get("url") or "",
    }


def evaluate_model_gran(model_key: str, gran: str, queries: List[EvalQuery], k: int = K):
    vs = load_vs(model_key, gran)
    rows = []  # per-hit rows
    per_query_metrics = []  # aggregate per query

    for q in queries:
        hits = vs.similarity_search(q.query, k=k)
        relevances = []

        for rank, d in enumerate(hits, start=1):
            rel = 1 if contains_any_keyword(d.page_content, q.keywords) else 0
            relevances.append(rel)

            meta = doc_meta_preview(d)
            rows.append(
                {
                    "model": model_key,
                    "granularity": gran,
                    "query": q.query,
                    "rank": rank,
                    "relevant": rel,
                    "preview": (d.page_content or "").replace("\n", " ")[:220],
                    **meta,
                }
            )

        if not relevances:
            relevances = [0] * k

        per_query_metrics.append(
            {
                "model": model_key,
                "granularity": gran,
                "query": q.query,
                "hit@1": 1 if (relevances[0] == 1) else 0,
                "hit@3": 1 if any(relevances[:3]) else 0,
                "hit@5": 1 if any(relevances[:5]) else 0,
                f"hit@{k}": 1 if any(relevances[:k]) else 0,
                "mrr@k": reciprocal_rank(relevances[:k]),
                "ndcg@k": ndcg(relevances[:k]),
            }
        )

    return rows, per_query_metrics


def summarize(per_query_metrics: List[Dict], k: int = K):
    # group by model+gran
    key = lambda r: (r["model"], r["granularity"])
    buckets: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for r in per_query_metrics:
        buckets[key(r)].append(r)

    summary = []
    for (model, gran), items in buckets.items():
        n = len(items)

        def avg(field): 
            return sum(r[field] for r in items) / n if n else 0.0

        row = {
            "model": model,
            "granularity": gran,
            "n_queries": n,
            "Hit@1": avg("hit@1"),
            "Hit@3": avg("hit@3"),
            "Hit@5": avg("hit@5"),
            f"Hit@{k}": avg(f"hit@{k}"),
            "MRR@K": avg("mrr@k"),
            "nDCG@K": avg("ndcg@k"),
        }
        summary.append(row)

    summary.sort(key=lambda r: (r["MRR@K"], r[f"Hit@{k}"]), reverse=True)
    return summary


def save_tables(run_dir: Path, hits: List[Dict], per_query: List[Dict], summary: List[Dict]):
    import csv

    run_dir.mkdir(parents=True, exist_ok=True)

    if hits:
        with (run_dir / "hits.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(hits[0].keys()))
            w.writeheader()
            w.writerows(hits)

    if per_query:
        with (run_dir / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_query[0].keys()))
            w.writeheader()
            w.writerows(per_query)

    if summary:
        with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)


def main():
    queries = load_queries(QUERIES_PATH)

    timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    run_dir = EVAL_DIR / timestamp

    all_hits: List[Dict] = []
    all_per_query: List[Dict] = []

    for mkey in MODELS_TO_EVAL:
        if mkey not in EMBED_MODELS:
            print(f"[skip] unknown model key: {mkey}")
            continue

        # ensure indexes exist for this model
        paths = model_index_dirs(mkey)
        missing = [g for g in GRANS if not (paths[g] / "index.faiss").exists()]
        if missing:
            print(f"[skip] {mkey}: missing indexes for {missing}. Build indexes first.")
            continue

        for g in GRANS:
            hits, pq = evaluate_model_gran(mkey, g, queries, k=K)
            all_hits.extend(hits)
            all_per_query.extend(pq)
            print(f"[done] {mkey}:{g} — evaluated {len(queries)} queries")

    summary = summarize(all_per_query, k=K)
    save_tables(run_dir, all_hits, all_per_query, summary)

    # pretty print summary
    print("\n=== Retrieval Summary ===")
    for row in summary:
        print(
            f"{row['model']:8s} {row['granularity']:6s} "
            f"n={row['n_queries']:3d}  "
            f"Hit@1={row['Hit@1']:.2f}  Hit@3={row['Hit@3']:.2f}  Hit@5={row['Hit@5']:.2f}  "
            f"Hit@{K}={row[f'Hit@{K}']:.2f}  MRR@K={row['MRR@K']:.3f}  nDCG@K={row['nDCG@K']:.3f}"
        )

    print(f"\nWrote results to: {run_dir}")


if __name__ == "__main__":
    main()

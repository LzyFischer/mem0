"""For one LOCOMO conversation: search memories per question and generate
short answers with the vLLM-served LLM.

Reads add_meta_conv{idx}.json (produced by add_memories.py) for the
collection name and user ids, then iterates the QA pairs.

Usage:
    python -m src.search_answer \
        --dataset dataset/locomo10.json \
        --conv_idx 0 \
        --out_dir results \
        --top_k 30
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

from tqdm import tqdm

from .prompts import ANSWER_PROMPT
from .utils import (
    build_mem0,
    filter_qa,
    get_model_name,
    get_openai_client,
    load_locomo,
    save_json,
)


def format_memories(results_a: list[dict], results_b: list[dict],
                    speaker_a: str, speaker_b: str) -> str:
    """Format retrieved memories as a single bulleted block.

    Mem0's `search` returns dicts with at least a `memory` field and
    optionally `created_at` / `metadata`. We label each line with the speaker
    whose memory it is and include the session timestamp if available.
    """
    lines: list[str] = []

    def add_block(results: list[dict], speaker: str):
        for r in results:
            mem_text = r.get("memory") or r.get("text") or ""
            if not mem_text:
                continue
            md = r.get("metadata") or {}
            dt = md.get("session_datetime") or r.get("created_at") or ""
            tag = f"({dt}) " if dt else ""
            lines.append(f"- [{speaker}] {tag}{mem_text}")

    add_block(results_a, speaker_a)
    add_block(results_b, speaker_b)
    return "\n".join(lines) if lines else "(no memories retrieved)"


def search_memories_for_question(mem, question: str, user_id: str,
                                 top_k: int) -> list[dict]:
    """Compatible with both the new mem0 API (filters={'user_id': ...}) and
    the legacy API (user_id=..., top_k=...)."""
    filters = {"user_id": user_id}
    # Try new API first
    try:
        res = mem.search(query=question, filters=filters, limit=top_k)
    except (TypeError, ValueError):
        try:
            res = mem.search(query=question, filters=filters, top_k=top_k)
        except (TypeError, ValueError):
            try:
                res = mem.search(query=question, user_id=user_id, limit=top_k)
            except (TypeError, ValueError):
                res = mem.search(query=question, user_id=user_id, top_k=top_k)
    if isinstance(res, dict) and "results" in res:
        return res["results"]
    return res or []


def answer_question(client, model: str, memories_block: str,
                    question: str, max_tokens: int = 128) -> str:
    prompt = ANSWER_PROMPT.format(memories=memories_block, question=question)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def run_one_conversation(
    conversation: dict,
    conv_idx: int,
    add_meta: dict,
    top_k: int,
    qdrant_root: str,
) -> list[dict]:
    speaker_a = add_meta["speaker_a"]
    speaker_b = add_meta["speaker_b"]
    user_id_a = add_meta["user_id_a"]
    user_id_b = add_meta["user_id_b"]
    collection = add_meta["collection"]

    # Point the embedder/vector store at the same dir used during ingestion.
    os.environ["QDRANT_PATH"] = add_meta["qdrant_path"]
    mem = build_mem0(collection_name=collection)
    client = get_openai_client()
    model = get_model_name()

    qa_items = filter_qa(conversation.get("qa", []))
    results: list[dict] = []

    for q in tqdm(qa_items, desc=f"conv {conv_idx} QA"):
        question = q.get("question", "")
        gold = q.get("answer", "")
        category = q.get("category")
        if not question:
            continue

        t0 = time.time()
        res_a = search_memories_for_question(mem, question, user_id_a, top_k)
        res_b = search_memories_for_question(mem, question, user_id_b, top_k)
        retrieval_time = time.time() - t0

        memories_block = format_memories(res_a, res_b, speaker_a, speaker_b)

        t0 = time.time()
        try:
            pred = answer_question(client, model, memories_block, question)
        except Exception as e:
            pred = ""
            print(f"[conv {conv_idx}] answer failed for '{question[:60]}...': {e}")
        gen_time = time.time() - t0

        results.append(
            {
                "conv_idx": conv_idx,
                "category": category,
                "question": question,
                "ground_truth": gold,
                "prediction": pred,
                "n_memories_a": len(res_a),
                "n_memories_b": len(res_b),
                "retrieval_time": round(retrieval_time, 3),
                "generation_time": round(gen_time, 3),
            }
        )

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset/locomo10.json")
    ap.add_argument("--conv_idx", type=int, required=True)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--top_k", type=int, default=30)
    ap.add_argument("--qdrant_root", default="./qdrant_data")
    args = ap.parse_args()

    data = load_locomo(args.dataset)
    conv = data[args.conv_idx]

    add_meta_path = os.path.join(args.out_dir, f"add_meta_conv{args.conv_idx}.json")
    if not os.path.exists(add_meta_path):
        raise SystemExit(
            f"Missing {add_meta_path}. Run add_memories.py for conv {args.conv_idx} first."
        )
    with open(add_meta_path, "r", encoding="utf-8") as f:
        add_meta = json.load(f)

    t0 = time.time()
    results = run_one_conversation(
        conversation=conv,
        conv_idx=args.conv_idx,
        add_meta=add_meta,
        top_k=args.top_k,
        qdrant_root=args.qdrant_root,
    )
    elapsed = time.time() - t0

    out_path = os.path.join(args.out_dir, f"results_conv{args.conv_idx}.json")
    save_json(
        {
            "conv_idx": args.conv_idx,
            "top_k": args.top_k,
            "elapsed_seconds": round(elapsed, 2),
            "n_questions": len(results),
            "results": results,
        },
        out_path,
    )
    print(f"[conv {args.conv_idx}] SEARCH done in {elapsed:.1f}s "
          f"over {len(results)} questions -> {out_path}")


if __name__ == "__main__":
    main()
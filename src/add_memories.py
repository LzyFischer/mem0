"""Ingest a single LOCOMO conversation into mem0.

For each session, we walk the turns in order. Following the mem0 evaluation
code, we treat each speaker as a separate `user_id`, so each speaker gets
their own memory store. Pairs of consecutive turns (speaker -> other) are
batched as a mini "user/assistant" exchange and sent to `memory.add(...)`
with the current session's datetime as metadata.

Usage:
    python -m src.add_memories \
        --dataset dataset/locomo10.json \
        --conv_idx 0 \
        --out_dir results
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from typing import Any

from tqdm import tqdm

from .utils import (
    build_mem0,
    iter_sessions,
    load_locomo,
    save_json,
    ensure_dir,
)


def _safe_add(mem, *, messages, user_id, metadata):
    """Compatible with both new mem0 API (filters={'user_id': ...}) and legacy."""
    filters = {"user_id": user_id}
    try:
        return mem.add(messages=messages, filters=filters, metadata=metadata)
    except (TypeError, ValueError):
        # Legacy API
        return mem.add(messages=messages, user_id=user_id, metadata=metadata)


def add_one_conversation(
    conversation: dict,
    conv_idx: int,
    qdrant_root: str,
) -> dict[str, Any]:
    """Ingest one LOCOMO conversation. Returns metadata about what we stored."""
    speaker_a = conversation["conversation"]["speaker_a"]
    speaker_b = conversation["conversation"]["speaker_b"]

    # Each conversation gets its own qdrant directory so memories don't leak.
    qdrant_path = os.path.join(qdrant_root, f"conv_{conv_idx}")
    if os.path.exists(qdrant_path):
        shutil.rmtree(qdrant_path)
    os.environ["QDRANT_PATH"] = qdrant_path

    # Two separate collections (one per speaker) inside the same qdrant store
    # would also work; we use two `user_id`s in a single collection per mem0's
    # original eval setup.
    collection = f"locomo_conv_{conv_idx}"
    mem = build_mem0(collection_name=collection)

    # Sanitize user ids for vector-store usage
    user_id_a = f"{speaker_a}_conv{conv_idx}".replace(" ", "_")
    user_id_b = f"{speaker_b}_conv{conv_idx}".replace(" ", "_")

    speaker_to_uid = {speaker_a: user_id_a, speaker_b: user_id_b}

    n_sessions = 0
    n_turns_added = 0
    for session_idx, session_dt, turns in iter_sessions(conversation):
        n_sessions += 1
        # Pair turns into (user, assistant) couples per speaker.
        # We do this twice: once with speaker_a as "user", once with speaker_b
        # as "user" — so both speakers' memories get populated correctly.
        for primary in (speaker_a, speaker_b):
            paired_msgs: list[dict] = []
            for t in turns:
                role = "user" if t["speaker"] == primary else "assistant"
                text = t.get("text") or t.get("clean_text") or ""
                if not text:
                    continue
                paired_msgs.append(
                    {
                        "role": role,
                        "name": t["speaker"],
                        "content": text,
                    }
                )
            if not paired_msgs:
                continue

            # Chunk so we don't blow the 16k context with the fact-extraction prompt
            CHUNK = 20  # ~12 turns per add()
            for i in range(0, len(paired_msgs), CHUNK):
                chunk = paired_msgs[i : i + CHUNK]
                try:
                    _safe_add(
                        mem,
                        messages=chunk,
                        user_id=speaker_to_uid[primary],
                        metadata={
                            "conv_idx": conv_idx,
                            "session_idx": session_idx,
                            "session_datetime": session_dt,
                        },
                    )
                    n_turns_added += len(chunk)
                except Exception as e:
                    print(
                        f"[conv {conv_idx}][session {session_idx}][{primary}] "
                        f"mem.add failed on chunk starting {i}: {e}"
                    )

    return {
        "conv_idx": conv_idx,
        "speaker_a": speaker_a,
        "speaker_b": speaker_b,
        "user_id_a": user_id_a,
        "user_id_b": user_id_b,
        "collection": collection,
        "qdrant_path": qdrant_path,
        "n_sessions": n_sessions,
        "n_turns_added": n_turns_added,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset/locomo10.json")
    ap.add_argument("--conv_idx", type=int, required=True,
                    help="Index of the conversation in locomo10.json (0..9)")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--qdrant_root", default="./qdrant_data",
                    help="Directory under which per-conversation qdrant dirs live")
    args = ap.parse_args()

    data = load_locomo(args.dataset)
    if args.conv_idx < 0 or args.conv_idx >= len(data):
        raise SystemExit(f"--conv_idx must be in [0, {len(data) - 1}]")

    ensure_dir(args.out_dir)
    ensure_dir(args.qdrant_root)

    t0 = time.time()
    meta = add_one_conversation(
        conversation=data[args.conv_idx],
        conv_idx=args.conv_idx,
        qdrant_root=args.qdrant_root,
    )
    meta["add_seconds"] = round(time.time() - t0, 2)

    out_path = os.path.join(args.out_dir, f"add_meta_conv{args.conv_idx}.json")
    save_json(meta, out_path)
    print(f"[conv {args.conv_idx}] ADD done in {meta['add_seconds']}s "
          f"({meta['n_turns_added']} turns over {meta['n_sessions']} sessions). "
          f"Meta -> {out_path}")


if __name__ == "__main__":
    main()
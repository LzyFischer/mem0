# Mem0 on LOCOMO with Qwen 2.5 3B Instruct (vLLM)

A self-contained, runnable port of the mem0 LOCOMO evaluation that swaps OpenAI for an open-source LLM (Qwen2.5-3B-Instruct) served through vLLM, and uses an open-source embedder (BAAI/bge-small-en-v1.5) via HuggingFace.

Metrics: **F1** and **BLEU-1** only (no LLM-judge).

## Project layout

```
mem0_locomo/
├── src/
│   ├── add_memories.py    # ingest LOCOMO conversations into mem0
│   ├── search_answer.py   # retrieve memories + answer each LOCOMO question
│   ├── evaluate.py        # compute F1 + BLEU-1 per file and overall
│   ├── prompts.py         # answer prompt (paraphrased from mem0/eval)
│   └── utils.py           # shared helpers
├── dataset/
│   └── locomo10.json      # download separately (see below)
├── results/               # generated per-conversation result JSONs
├── logs/
├── run_one.sh             # run a single conversation (idx 0..9)
├── run_all.sh             # run all 10 conversations
├── start_vllm.sh          # launches the vLLM OpenAI-compatible server
└── requirements.txt
```

## Setup

```bash
# 1. Python env (Python 3.10+)
pip install -r requirements.txt

# 2. Download the LOCOMO dataset
#    https://github.com/snap-research/locomo/blob/main/data/locomo10.json
#    Put it at: dataset/locomo10.json

# 3. Start the vLLM server (a separate terminal / tmux pane)
bash start_vllm.sh

# 4. Run everything
bash run_all.sh
```

## Notes

- mem0 needs an LLM for fact-extraction & memory updates and an embedder for the
  vector store. We point its `openai`-provider config at the local vLLM endpoint
  (vLLM exposes `/v1/chat/completions` so the OpenAI client works unchanged).
- Embeddings use HuggingFace (`huggingface` provider in mem0) so no separate
  embedding server is required.
- Vector store: a local Qdrant instance is spun up in-process per conversation
  to keep each conversation's memories isolated (one `user_id` per speaker).
- Adversarial questions (category 5) are filtered out (standard LOCOMO practice).

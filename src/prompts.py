"""
Answer prompt used when querying mem0 to answer a LOCOMO question.

Adapted (paraphrased) from mem0ai/mem0 evaluation/prompts.py to match the
intent of their LOCOMO evaluation setup, while keeping the surface short so
a 3B model can follow it.
"""

ANSWER_PROMPT = """You are a memory-grounded question-answering assistant.

You will be given:
- A set of MEMORIES extracted from a long, multi-session conversation between
  two speakers.
- A QUESTION about that conversation.

Rules:
1. Use ONLY the information in the memories. Do not invent facts.
2. Do not repeat the question. Do not say "Based on the memories...".
   Just answer.

MEMORIES (from both speakers):
{memories}

QUESTION: {question}

ANSWER:"""

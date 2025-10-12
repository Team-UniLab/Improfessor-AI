from typing import List


def format_keys(keys: List[str]) -> str:
    return "\n".join(f"[{i}] {k}" for i, k in enumerate(keys, 1))

def format_sents(sents: List[str]) -> str:
    return "\n".join(f"\"{s}\"" for s in sents)

def build_prompt(prompt: str, keys: List[str], phrs: List[str]) -> str:
    return prompt.format(
        KEYS=format_keys(keys),
        PHRS=format_sents(phrs),
    )
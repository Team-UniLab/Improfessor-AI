# preprocessing for supervision(SFT, DPO) by detailed scoring
import re
import os
import json
import argparse
import xml.etree.ElementTree as ET

from typing import List, Dict, Any
from sklearn.model_selection import train_test_split


def invalid_special(xml_string: str) -> bool:
    """
    True  -> invalid (Wrong special entity)
    False -> valid   (XML special entity)
    """
    allowed = ("&lt;", "&gt;", "&amp;", "&quot;", "&apos;")

    safe = xml_string
    for ent in allowed:
        safe = safe.replace(ent, "")

    try:
        root = ET.fromstring(safe)
    except Exception:
        return True

    def walk(elem):
        if elem.text and re.search(r"[<>&\"']", elem.text):
            return True
        if elem.tail and re.search(r"[<>&\"']", elem.tail):
            return True
        for child in elem:
            if walk(child):
                return True
        return False

    return walk(root)

def invalid_language(text: str) -> bool:
    if not text:
        return False
    # English, Korean, number, space, basic punctuation, and view symbols
    allowed = re.compile(r"^[a-zA-Z0-9\uAC00-\uD7AF\s.,!?\"'()①②③④⑤:;<>/&=\-\n]*$")
    return not bool(allowed.match(text))


def score_answer(answer: str) -> float:
    """
    score = 1.0 → for SFT, DPO chosen
    score >= 0.95 → for DPO chosen
    score < 0.95 → for DPO rejected
    """
    score = 1.0
    try:
        root = ET.fromstring(answer.strip())
    except Exception:
        return 0.0

    # 1. XML parsing
    if root.tag != "problems":
        return 0.0

    problems = root.findall("problem")

    # 2. Number of problems
    if len(problems) != 5:
        score -= 0.25

    # 3. Structure of problems
    types = [p.findtext("type") for p in problems]
    if types.count("객관식") != 2:
        score -= 0.2
    if types.count("단답형") != 2:
        score -= 0.2
    if types.count("주관식") != 1:
        score -= 0.2

    for p in problems:
        pnum = p.find("number")
        ptype = p.find("type")
        pcont = p.find("content")
        pdesc = p.find("description")
        pans = p.find("answer")

        if pnum is None or ptype is None or pcont is None or pans is None:
            score -= 0.3
            continue

        t = ptype.text.strip() if ptype.text else ""
        if t == "객관식":
            if pdesc is None:
                score -= 0.2
            if not all(opt in (pcont.text or "") for opt in ["①", "②", "③", "④", "⑤"]):
                score -= 0.2
            if not re.fullmatch(r"[①②③④⑤]", pans.text.strip() if pans.text else ""):
                score -= 0.2
        elif t == "단답형":
            if pdesc is None:
                score -= 0.2
        elif t == "주관식":
            if pdesc is not None:
                score -= 0.2
        else:
            score -= 0.3

    # 4. Sequence of number
    numbers = [int(p.findtext("number") or 0) for p in problems if p.find("number") is not None]
    if numbers != list(range(1, 6)):
        score -= 0.1

    # 5. Special characters entity
    if invalid_special(answer):
        score -= 0.15

    # 6. Language check
    for p in problems:
        for tag in ["content", "description", "answer"]:
            elem = p.find(tag)
            if elem is not None and invalid_language(elem.text or ""):
                score -= 0.05
                break

    return max(score, 0.0)


def is_sft(score: float) -> bool:
    return score >= 1.0


def is_chosen(score: float, threshold: float = 0.95) -> bool:
    return score >= threshold


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: str, data: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def build_datasets(files: List[str], threshold: float = 0.95):
    datasets = [load_jsonl(f) for f in files]
    length = len(datasets[0])

    sft_samples = []
    dpo_samples = []

    for idx in range(length):
        group = [ds[idx] for ds in datasets]
        language = group[0]["metadata"].get("language", "unknown")
        prompt = group[0]["prompt"]

        scored = []
        for g in group:
            s = score_answer(g["answer"])
            scored.append({"answer": g["answer"], "score": s})

        # Build SFT data
        for s in scored:
            if is_sft(s["score"]):
                sft_samples.append({"prompt": prompt, "response": s["answer"], "language": language})

        # Build DPO data
        scores_sorted = sorted(scored, key=lambda x: x["score"], reverse=True)
        max_s = scores_sorted[0]
        min_s = scores_sorted[-1]

        if is_chosen(max_s["score"], threshold) and not is_chosen(min_s["score"], threshold):
            dpo_samples.append({
                "chosen": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": max_s["answer"]}
                ],
                "rejected": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": min_s["answer"]}
                ],
                "score_chosen": max_s["score"],
                "score_rejected": min_s["score"],
                "language": language
            })
        # else: all chosen or all rejected → skip

    return sft_samples, dpo_samples


def train_eval_split(data: List[Dict[str, Any]], test_size=0.05):
    labels = [d["language"] for d in data]
    train, eval_ = train_test_split(
        data,
        test_size=test_size,
        stratify=labels if len(set(labels)) > 1 else None,
        random_state=42,
    )
    for d in train + eval_:
        d.pop("language", None)
    return train, eval_



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--t03", type=str, default="../../dataset/answers/results.T0.3.jsonl")
    parser.add_argument("--t07", type=str, default="../../dataset/answers/results.T0.7.jsonl")
    parser.add_argument("--t10", type=str, default="../../dataset/answers/results.T1.0.jsonl")
    parser.add_argument("--sft_train", type=str, default="./sft/sft_train.jsonl")
    parser.add_argument("--sft_eval", type=str, default="./sft/sft_eval.jsonl")
    parser.add_argument("--dpo_train", type=str, default="./dpo/dpo_train.jsonl")
    parser.add_argument("--dpo_eval", type=str, default="./dpo/dpo_eval.jsonl")
    parser.add_argument("--threshold", type=float, default=0.95)
    args = parser.parse_args()

    sft, dpo = build_datasets([args.t03, args.t07, args.t10], threshold=args.threshold)
    sft_train, sft_eval = train_eval_split(sft, test_size=0.05)
    dpo_train, dpo_eval = train_eval_split(dpo, test_size=0.05)

    save_jsonl(args.sft_train, sft_train)
    save_jsonl(args.sft_eval, sft_eval)
    save_jsonl(args.dpo_train, dpo_train)
    save_jsonl(args.dpo_eval, dpo_eval)

    print(f"SFT train: {len(sft_train)}, eval: {len(sft_eval)}")
    print(f"DPO train: {len(dpo_train)}, eval: {len(dpo_eval)}")


if __name__ == "__main__":
    main()

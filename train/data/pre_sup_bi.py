# preprocessing for supervision(SFT, DPO) by binary classification
import re
import os
import json
import random
import argparse
import xml.etree.ElementTree as ET

from collections import defaultdict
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


def is_valid(answer: str) -> bool:
    try:
        # 1. XML parsing
        root = ET.fromstring(answer.strip())
        if root.tag != "problems":
            return False

        problems = root.findall("problem")
        if len(problems) != 5:
            return False
        
        # 2. Distribution of problem type
        types = [p.findtext("type") for p in problems]
        if types.count("객관식") != 2: return False
        if types.count("단답형") != 2: return False
        if types.count("주관식") != 1: return False

        # 3. Check structure per problem
        for p in problems:
            pnum = p.find("number")
            ptype  = p.find("type")
            pcont = p.find("content")
            pdesc = p.find("description")
            pans = p.find("answer")

            if pnum is None or ptype is None or pcont is None or pans is None:
                return False

            t = ptype.text.strip() if ptype.text else ""

            # --- Multiple choice question ---
            if t == "객관식":
                if pdesc is None:
                    return False
                if not all(opt in (pcont.text or "") for opt in ["①", "②", "③", "④", "⑤"]):
                    return False
                if not re.fullmatch(r"[①②③④⑤]", pans.text.strip() if pans.text else ""):
                    return False
            # --- Short answer ---
            elif t == "단답형":
                if pdesc is None:
                    return False
            # --- 주관식 ---
            elif t == "주관식":
                if pdesc is not None:
                    return False

            else:
                return False
            
        # 4. Check sequence of number
        numbers = [int(p.findtext("number")) for p in problems if p.find("number") is not None]
        if numbers != list(range(1, 6)):
            return False
        
        # 5. Check special characters
        if invalid_special(answer):
            return False
        
        # 6. Check language validity
        for p in problems:
            for tag in ["content", "description", "answer"]:
                elem = p.find(tag)
                if elem is not None and invalid_language(elem.text or ""):
                    return False
        
        return True

    except Exception:
        return False
    


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
    
def save_jsonl(path: str, data: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def build_datasets(files: List[str]):
    """
    Input: Llama's response data folder
    Output: SFT data, DPO data
    """
    datasets = [load_jsonl(f) for f in files]
    length = len(datasets[0])

    sft_samples = []
    dpo_samples = []

    for idx in range(length):
        group = [ds[idx] for ds in datasets]

        language = group[0]["metadata"]["language"]
        prompt = group[0]["prompt"]

        valid_answers = []
        invalid_answers = []

        for g in group:
            if is_valid(g["answer"]):
                valid_answers.append(g["answer"])
            else:
                invalid_answers.append(g["answer"])

        # Build SFT data
        for ans in valid_answers:
            sft_samples.append({
                "prompt": prompt,
                "response": ans,
                "language": language
            })

        # Build DPO data
        if valid_answers and invalid_answers:
            chosen = valid_answers[0]
            rejected = invalid_answers[0]
            dpo_samples.append({
                "chosen": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": chosen}
                ],
                "rejected": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": rejected}
                ],
                "score_chosen": 1.0,
                "score_rejected": 0.0,
                "language": language
            })

    return sft_samples, dpo_samples


def train_eval_split(data: List[Dict[str, Any]], test_size=0.05):
    # Consider language ratio (en/ko)
    labels = [d["language"] for d in data]
    train, eval_ = train_test_split(
        data,
        test_size=test_size,
        stratify=labels,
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
    args = parser.parse_args()

    sft, dpo = build_datasets([args.t03, args.t07, args.t10])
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
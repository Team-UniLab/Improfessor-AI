import os
import json
import argparse

from tqdm import tqdm
from pathlib import Path
from typing import Dict, List
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

from extract.extract import extract_text, KeyExtractor
from extract.prompt import build_prompt


def open_jsonl(base_out: str, temps: List[float]) -> Dict[float, any]:
    p = Path(base_out)
    p.parent.mkdir(parents=True, exist_ok=True)
    handles = {}
    for t in temps:
        fname = f"{p.stem}.T{t}.jsonl"
        fpath = p.parent / fname
        handles[t] = open(fpath, "a", encoding="utf-8")
    return handles


def close_jsonl(handles: Dict[float, any]):
    for f in handles.values():
        try:
            f.flush()
            os.fsync(f.fileno())
            f.close()
        except Exception:
            pass


def load_done(base_out: str, temps: List[float]) -> Dict[float, set]:
    p = Path(base_out)
    done = {t: set() for t in temps}
    for t in temps:
        fname = f"{p.stem}.T{t}.jsonl"
        fpath = p.parent / fname
        if fpath.exists():
            with open(fpath, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        meta = rec.get("metadata", {})
                        key = f"{meta.get('language','')}|{meta.get('category','')}|{meta.get('title','')}|{meta.get('section','')}|{meta.get('num_keyphrases',0)}"
                        done[t].add(key)
                    except Exception:
                        pass
    return done


def process_all(input_root: str, prompt_text: str, output_path: str, temperatures: List[float]):
    root = Path(input_root)
    extractor = KeyExtractor()

    llm = LLM(
        model="meta-llama/Llama-3.3-70B-Instruct", 
        dtype="bfloat16",
        max_model_len=8192,
        tensor_parallel_size=2,
        gpu_memory_utilization=0.87
    )
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.3-70B-Instruct")

    out_handles = open_jsonl(output_path, temperatures)
    done = load_done(output_path, temperatures)

    try:
        files = list(root.rglob("*.txt"))
        for file_path in tqdm(files, desc="Processing files", position=0, leave=True):
            # Parse metadata
            rel = file_path.relative_to(root)
            parts = rel.parts
            language = parts[0] if len(parts) >= 1 else "Unknown"
            category = parts[1] if len(parts) >= 2 else "Unknown"
            title = parts[2] if len(parts) >= 3 else "Unknown"
            section = file_path.stem

            text = extract_text(str(file_path))
            if not text:
                continue

            keywords = extractor.extract_keywords(text, topN=15)
            
            for temp in tqdm(temperatures, desc="  Temperatures", position=1, leave=False):
                chat_prompts = []
                raw_prompts = []
                metas = []

                for n in tqdm([10, 15, 20, 25, 30], desc="    Keyphrases", position=2, leave=False):
                    kps = extractor.extract_keyphrases(text, topN=n)

                    key = f"{language}|{category}|{title}|{section}|{len(kps)}"
                    if key in done[temp]:
                        continue

                    raw_prompt = build_prompt(prompt_text, keywords, kps)
                    # Too long prompt
                    token_len = len(tokenizer.encode(raw_prompt))
                    if token_len > 4000:
                        print(f"[SKIP] prompt too long ({token_len} tokens): {file_path}")
                        continue

                    chat = [{"role": "user", "content": raw_prompt}]
                    chat_prompt = tokenizer.apply_chat_template(
                        chat,
                        tokenize=False,
                        add_generation_prompt=True
                    )

                    chat_prompts.append(chat_prompt)
                    raw_prompts.append(raw_prompt)
                    metas.append({
                        "language": language,
                        "category": category,
                        "title": title,
                        "section": section,
                        "num_keywords": len(keywords),
                        "keywords": keywords,
                        "num_keyphrases": len(kps),
                        "keyphrases": kps,
                        "temperature": temp,
                    })

                sampling_params = SamplingParams(temperature=temp, max_tokens=4096)
                outputs = llm.generate(chat_prompts, sampling_params, use_tqdm=False)

                # Record results
                fout = out_handles[temp]
                for out, meta, raw_prompt in zip(outputs, metas, raw_prompts):
                    answer = out.outputs[0].text if out.outputs else ""
                    record = {
                        "prompt": raw_prompt,
                        "answer": answer,
                        "metadata": meta
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fout.flush()
                    os.fsync(fout.fileno())

    finally:
        close_jsonl(out_handles)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_root", default="./courses/WIKI", help="Input WIKI root folder")
    ap.add_argument("--prompt_file", default="./extract/prompt.txt", help="Prompt template txt file")
    ap.add_argument("--out", default="./answers/results.jsonl", help="Output JSONL base path")
    ap.add_argument(
        "--temps",
        default="0.3,0.7,1.0",
        help="Comma-separated temperatures, e.g. '0.3,0.7,1.0'"
    )
    args = ap.parse_args()
    temperatures = [float(t.strip()) for t in args.temps.split(",") if t.strip()]

    with open(args.prompt_file, "r", encoding="utf-8") as f:
        prompt_text = f.read()
    
    process_all(args.input_root, prompt_text, args.out, temperatures)

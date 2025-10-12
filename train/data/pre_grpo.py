import os
import json
import argparse
import random
from pathlib import Path
from typing import List, Dict, Any

import sys
sys.path.append('../../dataset/extract')
from extract import extract_text, KeyExtractor
from prompt import build_prompt


def load_prompt(prompt_dir: str) -> str:
    prompt_path = os.path.join(prompt_dir, 'prompt.txt')
    with open(prompt_path, 'r', encoding='utf-8') as f:
        return f.read().strip()


def process_file(file_path: str, extractor: KeyExtractor, prompt_template: str, 
                 source: str, course: str, filename: str) -> List[Dict[str, Any]]:
    try:
        text = extract_text(file_path)
        if not text.strip():
            print(f"Warning: Empty text extracted from {file_path}")
            return []
        
        results = []
        num_phrs = [10, 15, 20, 25, 30]
        
        for keyphrase_count in num_phrs:
            extracted = extractor.extract_keys(text, num_words=15, num_phrases=keyphrase_count)
            keywords = extracted['KeyWords']
            keyphrases = extracted['KeyPhrases']
            
            prompt = build_prompt(prompt_template, keywords, keyphrases)
            
            # Construct GRPO dataset
            data = {
                "prompt": prompt,
                "keywords": keywords,
                "keyphrases": keyphrases,
                "metadata": {
                    "source": source,
                    "course": course,
                    "file": filename,
                    "num_keywords": len(keywords),
                    "num_keyphrases": len(keyphrases)
                }
            }
            results.append(data)
        
        return results
    
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return []


def collect_files(input_path: str) -> List[tuple]:
    files = []
    sources = ['Books', 'KOCW', 'Yale']
    
    for source in sources:
        source_path = os.path.join(input_path, source)
        if not os.path.exists(source_path):
            print(f"Warning: {source_path} does not exist, skipping...")
            continue
            
        for course_name in os.listdir(source_path):
            course_path = os.path.join(source_path, course_name)
            if not os.path.isdir(course_path):
                continue
                
            for filename in os.listdir(course_path):
                file_path = os.path.join(course_path, filename)
                if os.path.isfile(file_path) and filename.lower().endswith(('.pdf', '.txt')):
                    files.append((file_path, source, course_name, filename))
    
    return files


def split_train_eval(files: List[tuple], train_ratio: float = 0.95) -> tuple:
    random.shuffle(files)
    split_idx = int(len(files) * train_ratio)
    train_files = files[:split_idx]
    eval_files = files[split_idx:]
    
    return train_files, eval_files


def save_jsonl(data_list: List[Dict[str, Any]], output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for data in data_list:
            f.write(json.dumps(data, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Generate GRPO dataset from course materials')
    parser.add_argument('--input_path', default='../../dataset/courses', 
                       help='Path to courses directory')
    parser.add_argument('--output_path', default='./grpo',
                       help='Output directory for grpo data')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for train/eval split')    
    args = parser.parse_args()
    
    random.seed(args.seed)
    
    input_path = args.input_path
    output_path = args.output_path
    extract_dir = '../../dataset/extract'
    
    if not os.path.exists(input_path):
        print(f"Error: Input path {input_path} does not exist")
        return
    
    if not os.path.exists(extract_dir):
        print(f"Error: Extract directory {extract_dir} does not exist")
        return
    
    try:
        prompt_template = load_prompt(extract_dir)
    except Exception as e:
        print(f"Error loading prompt template: {str(e)}")
        return
    
    extractor = KeyExtractor()
    
    print("Collecting files...")
    all_files = collect_files(input_path)
    print(f"Found {len(all_files)} files to process")
    
    if not all_files:
        print("No files found to process")
        return
    
    train_files, eval_files = split_train_eval(all_files)
    print(f"Train files: {len(train_files)}, Eval files: {len(eval_files)}")
    
    train_data = []
    eval_data = []
    
    print("Processing train files...")
    for i, (file_path, source, course, filename) in enumerate(train_files):
        print(f"Processing train file {i+1}/{len(train_files)}: {file_path}")
        file_results = process_file(file_path, extractor, prompt_template, source, course, filename)
        train_data.extend(file_results)
    
    print("Processing eval files...")
    for i, (file_path, source, course, filename) in enumerate(eval_files):
        print(f"Processing eval file {i+1}/{len(eval_files)}: {file_path}")
        file_results = process_file(file_path, extractor, prompt_template, source, course, filename)
        eval_data.extend(file_results)
    
    train_output = os.path.join(output_path, 'grpo_train.jsonl')
    eval_output = os.path.join(output_path, 'grpo_eval.jsonl')
    
    print(f"Saving {len(train_data)} train samples to {train_output}")
    save_jsonl(train_data, train_output)
    
    print(f"Saving {len(eval_data)} eval samples to {eval_output}")
    save_jsonl(eval_data, eval_output)
    
    print("Dataset generation completed!")
    print(f"Train samples: {len(train_data)} (from {len(train_files)} files)")
    print(f"Eval samples: {len(eval_data)} (from {len(eval_files)} files)")


if __name__ == "__main__":
    main()
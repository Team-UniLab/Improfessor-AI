import re
import numpy as np
import xml.etree.ElementTree as ET

from typing import List, Dict, Optional
from collections import Counter
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity



def parse_xml(xml_output: str) -> Optional[List[Dict[str, str]]]:
    try:
        if '<?xml' in xml_output:
            xml_output = xml_output[xml_output.find('?>') + 2:].strip()
        root = ET.fromstring(xml_output)
    except:
        return None
    
    problems = []
    for problem_elem in root.findall('.//problem'):
        problem = {}
        for field in ['number', 'type', 'content', 'description', 'answer']:
            elem = problem_elem.find(field)
            problem[field] = elem.text if elem is not None and elem.text else ''
        problems.append(problem)
    
    return problems if problems else None


def format_reward(xml_output: str, 
                  short_max: int = 10,
                  essay_min: int = 100,
                  desc_min: int = 30,
                  verbose: bool = False) -> float:
    """
    Evaluate structural correctness and format compliance.
    
    Checks:
    - Problem count (must be 5)
    - Problem type distribution (2 MCQ, 2 short, 1 essay)
    - Field completeness and length requirements
    
    Returns:
        float: Score in [0, 0.4] (weighted by 0.4)
    """
    problems = parse_xml(xml_output)
    if problems is None:
        if verbose:
            print("    [Format] XML parsing failed")
        return 0.0
    
    score = 1.0
    penalties = []
    
    # Critical: Must have exactly 5 problems
    if len(problems) != 5:
        score *= 0.05
        penalties.append(f"problem count={len(problems)} (expect 5)")
    
    # Problem type distribution must match specification
    type_counts = Counter(p['type'] for p in problems)
    if type_counts.get('객관식', 0) != 2:
        score *= 0.3
        penalties.append(f"MCQ={type_counts.get('객관식', 0)} (expect 2)")
    if type_counts.get('단답형', 0) != 2:
        score *= 0.3
        penalties.append(f"Short={type_counts.get('단답형', 0)} (expect 2)")
    if type_counts.get('주관식', 0) != 1:
        score *= 0.3
        penalties.append(f"Essay={type_counts.get('주관식', 0)} (expect 1)")
    
    for idx, problem in enumerate(problems):
        problem_type = problem['type']
        
        if problem_type == '객관식':
            content = problem['content']
            answer = problem['answer']
            
            # MCQ must have all 5 choices
            choices = ['①', '②', '③', '④', '⑤']
            missing = sum(1 for c in choices if c not in content)
            if missing > 0:
                score *= (1 - 0.15 * missing)
                penalties.append(f"P{idx+1}: missing {missing} choices")
            
            # Answer must start with choice marker
            if not any(answer.startswith(c) for c in choices):
                score *= 0.5
                penalties.append(f"P{idx+1}: invalid answer format")
        
        elif problem_type == '단답형':
            if len(problem['answer']) > short_max:
                score *= 0.5
                penalties.append(f"P{idx+1}: answer too long ({len(problem['answer'])} chars)")
        
        elif problem_type == '주관식':
            if len(problem['answer']) < essay_min:
                score *= 0.5
                penalties.append(f"P{idx+1}: answer too short ({len(problem['answer'])} chars)")
        
        # Required fields must not be empty
        required_fields = ['number', 'type', 'content', 'answer']
        for field in required_fields:
            if not problem[field].strip():
                score *= 0.2
                penalties.append(f"P{idx+1}: empty {field}")

        # Non-essay problems must have description
        if problem_type != '주관식':
            desc = problem.get('description', '')
            if not desc.strip():
                score *= 0.5
                penalties.append(f"P{idx+1}: no description")
            elif len(desc) < desc_min:
                score *= 0.5
                penalties.append(f"P{idx+1}: description too short ({len(desc)} chars)")
    
    if verbose and penalties:
        print(f"    [Format] Penalties: {', '.join(penalties)}")
    
    # Scale to weighted range [0, 0.4]
    return max(0.0, score) * 0.4


# Singleton pattern for embedding model
_similarity_model = None

def get_similarity_model():
    """Load sentence embedding model (cached after first call)."""
    global _similarity_model
    if _similarity_model is None:
        print("[Keyword] Loading similarity model...")
        _similarity_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        print("[Keyword] Model loaded")
    return _similarity_model


def diversity_reward(xml_output: str,
                     content_similarity_threshold: float = 0.5,
                     choice_similarity_threshold: float = 0.5,
                     verbose: bool = False) -> float:
    """
    Evaluate diversity of problem content and MCQ options.
    
    - Problem contents: Jaccard similarity
    - MCQ options: sentence-transformer + cosine similarity
    
    Returns:
        float: Score in [0, 0.4] (weighted by 0.4)
    """
    problems = parse_xml(xml_output)
    if problems is None:
        if verbose:
            print("    [Diversity] XML parsing failed")
        return 0.0
    
    problem_contents = [p['content'] for p in problems if p['content']]
    if len(problem_contents) < 5:
        if verbose:
            print(f"    [Diversity] Insufficient problems: {len(problem_contents)}/5")
        return 0.0
    
    def jaccard_similarity(text1: str, text2: str) -> float:
        """Compute Jaccard similarity between two texts."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        return intersection / union if union > 0 else 0.0
    
    # 1. Problem Content Diversity
    similarities = []
    high_similarity_count = 0 
    for i in range(len(problem_contents)):
        for j in range(i + 1, len(problem_contents)):
            sim = jaccard_similarity(problem_contents[i], problem_contents[j])
            similarities.append(sim)
            
            if sim > content_similarity_threshold:
                high_similarity_count += 1
    
    if not similarities:
        content_diversity = 1.0
    else:
        avg_similarity = np.mean(similarities)    
        content_diversity = 1 - avg_similarity
        
        # Penalize high similarity pairs
        if high_similarity_count > 0:
            content_diversity *= (1 - 0.4 * high_similarity_count)
            if verbose:
                print(f"    [Diversity] High content similarity pairs: {high_similarity_count}")
    
    # 2. MCQ Choice Diversity
    mcq_problems = [p for p in problems if p['type'] == '객관식']
    
    if not mcq_problems:
        choice_diversity = 1.0
    else:
        model = get_similarity_model()
        
        choice_diversity_scores = []
        total_high_sim_choices = 0
        
        for mcq_idx, problem in enumerate(mcq_problems):
            content = problem['content']
            
            # Extract choices using regex
            # Pattern: ① text ② text ... or ①text②text...
            choices = re.split(r'[①②③④⑤]', content)
            choices = [c.strip() for c in choices if c.strip()]
            
            if len(choices) < 2:
                # Can't measure diversity with < 2 choices
                continue
            
            # Compute embeddings for all choices in this problem
            choice_embeddings = model.encode(choices)
            choice_embeddings_array = np.array(choice_embeddings)
            
            # Compute pairwise cosine similarities
            similarity_matrix = cosine_similarity(choice_embeddings_array, choice_embeddings_array)
            
            # Extract upper triangle (avoid diagonal and duplicates)
            high_sim_pairs = 0
            pairwise_sims = []
            
            for i in range(len(choices)):
                for j in range(i + 1, len(choices)):
                    sim = similarity_matrix[i][j]
                    pairwise_sims.append(sim)
                    
                    if sim > choice_similarity_threshold:
                        high_sim_pairs += 1
                        if verbose:
                            print(f"    [Diversity] MCQ {mcq_idx+1} high similarity: '{choices[i][:20]}...' vs '{choices[j][:20]}...' (sim={sim:.3f})")
            
            total_high_sim_choices += high_sim_pairs
            
            # Calculate diversity score for this MCQ
            if pairwise_sims:
                avg_choice_sim = np.mean(pairwise_sims)
                mcq_diversity = 1 - avg_choice_sim
                
                # Apply penalty for high similarity pairs
                if high_sim_pairs > 0:
                    mcq_diversity *= (1 - 0.4 * high_sim_pairs)
                
                choice_diversity_scores.append(mcq_diversity)
        
        if choice_diversity_scores:
            choice_diversity = np.mean(choice_diversity_scores)
            if verbose:
                print(f"    [Diversity] Total high similarity choice pairs: {total_high_sim_choices}")
        else:
            choice_diversity = 1.0
    
    # 60% content diversity, 40% choice diversity
    final_diversity = content_diversity * 0.6 + choice_diversity * 0.4
    
    if verbose:
        print(f"    [Diversity] Content={content_diversity:.3f}, Choice={choice_diversity:.3f}, Final={final_diversity:.3f}")
    
    # Scale to weighted range [0, 0.2]
    return max(0.0, final_diversity) * 0.4


def language_reward(xml_output: str, verbose: bool = False) -> float:
    """
    Evaluate language purity (penalize non-Korean/English characters).
    
    Checks for presence of Chinese, Japanese, or other unexpected characters.
    
    Returns:
        float: Score in [0, 0.2] (weighted by 0.2)
    """
    problems = parse_xml(xml_output)
    if problems is None:
        if verbose:
            print("    [Language] XML parsing failed")
        return 0.0
    
    # Collect all text
    all_text = []
    for problem in problems:
        all_text.append(problem.get('content', ''))
        all_text.append(problem.get('description', ''))
        all_text.append(problem.get('answer', ''))
    
    combined_text = ' '.join(all_text)

    # Check for XML special characters (before cleaning)
    xml_special_chars = ['&', '<', '>', '"', "'"]
    xml_special_count = sum(combined_text.count(char) for char in xml_special_chars)

     # Apply penalty for XML special characters (0.1 penalty per occurrence, max 0.5 total penalty)
    xml_penalty = min(0.1 * xml_special_count, 0.5)
    
    if verbose and xml_special_count > 0:
        char_details = [f"{char}:{combined_text.count(char)}" for char in xml_special_chars if combined_text.count(char) > 0]
        print(f"    [Language] XML special chars found: {', '.join(char_details)} (total={xml_special_count})")
    
    # Remove allowed characters (numbers, punctuation, choice markers)
    text_cleaned = re.sub(r'[①②③④⑤\d\s<>/.,!?;:\-\'\"(){}[\]]', '', combined_text)
    
    if len(text_cleaned) == 0:
        if verbose:
            print("    [Language] No text to analyze")
        # Apply only XML penalty if present
        final_score = max(0.0, 1.0 - xml_penalty)
        return final_score * 0.2
    
    # Count character types
    korean_chars = 0
    english_chars = 0
    other_chars = 0
    
    for char in text_cleaned:
        if '\uac00' <= char <= '\ud7a3' or '\u1100' <= char <= '\u11ff' or '\u3130' <= char <= '\u318f':
            korean_chars += 1
        elif ('A' <= char <= 'Z') or ('a' <= char <= 'z'):
            english_chars += 1
        else:
            other_chars += 1
    
    total_chars = korean_chars + english_chars + other_chars
    
    if total_chars == 0:
        # Apply only XML penalty if present
        final_score = max(0.0, 1.0 - xml_penalty)
        return final_score * 0.2
    
    # Progressive penalty based on ratio of unwanted characters
    other_ratio = other_chars / total_chars
    
    if other_ratio == 0:
        score = 1.0
    elif other_ratio < 0.05:
        score = 0.8
    elif other_ratio < 0.1:
        score = 0.6
    elif other_ratio < 0.2:
        score = 0.4
    else:
        score = 0.0
    
    if verbose:
        print(f"    [Language] Korean={korean_chars}, English={english_chars}, Other={other_chars} (ratio={other_ratio:.3f})")
        if other_ratio > 0.05:
            print(f"    [Language] Character type penalty applied! Score before XML penalty={score:.3f}")
    
    # Apply both penalties
    final_score = max(0.0, score - xml_penalty)
    
    if verbose and xml_penalty > 0:
        print(f"    [Language] XML penalty={xml_penalty:.3f}, Final score={final_score:.3f}")
    
    # Scale to weighted range [0, 0.2]
    return final_score * 0.2



def format_reward_func(prompts, completions, completion_ids, **kwargs):
    """Wrapper for format reward to match GRPO interface."""
    rewards = []
    for comp in completions:
        # Extract text from completion
        if isinstance(comp, list):
            if len(comp) > 0 and isinstance(comp[0], dict):
                assistant_msgs = [m for m in comp if m.get('role') == 'assistant']
                comp = assistant_msgs[0].get('content', '') if assistant_msgs else ''
            else:
                comp = str(comp)
        elif isinstance(comp, dict):
            comp = comp.get('content', '')
        else:
            comp = str(comp)
        
        rewards.append(format_reward(comp, verbose=False))
    return rewards


def diversity_reward_func(prompts, completions, completion_ids, **kwargs):
    """Wrapper for diversity reward to match GRPO interface."""
    rewards = []
    for comp in completions:
        # Extract text
        if isinstance(comp, list):
            if len(comp) > 0 and isinstance(comp[0], dict):
                assistant_msgs = [m for m in comp if m.get('role') == 'assistant']
                comp = assistant_msgs[0].get('content', '') if assistant_msgs else ''
            else:
                comp = str(comp)
        elif isinstance(comp, dict):
            comp = comp.get('content', '')
        else:
            comp = str(comp)
        
        rewards.append(diversity_reward(comp, verbose=False))
    return rewards


def language_reward_func(prompts, completions, completion_ids, **kwargs):
    """Wrapper for language reward to match GRPO interface."""
    rewards = []
    for comp in completions:
        # Extract text
        if isinstance(comp, list):
            if len(comp) > 0 and isinstance(comp[0], dict):
                assistant_msgs = [m for m in comp if m.get('role') == 'assistant']
                comp = assistant_msgs[0].get('content', '') if assistant_msgs else ''
            else:
                comp = str(comp)
        elif isinstance(comp, dict):
            comp = comp.get('content', '')
        else:
            comp = str(comp)
        
        rewards.append(language_reward(comp, verbose=False))
    return rewards

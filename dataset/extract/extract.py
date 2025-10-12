import os
import re
import fitz
import logging
from typing import List, Set, Dict, Any


logging.basicConfig(level=logging.INFO)
log = logging.getLogger("")

def extract_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        with fitz.open(path) as doc:
            texts = [(p.get_text("text") or "") for p in doc]
        text = "\n\n".join(texts)
    elif ext == ".txt":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    else:
        log.warning(f"Unsupported file extension: {ext}")
        raise SystemExit(1)
    text = re.sub(r"-\n", "", text)
    text = re.sub(r"(?<![.!?:;])\n(?!\n)", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


class KeyExtractor:
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.stopwords: Set[str] = self._load_stopwords()

        # Regular Expression Rules
        self._noise = re.compile(r"[^가-힣a-zA-Z\s]")             # Non-Korean/English
        self._split = re.compile(r"[\.!\?]+")                     # Sentence delimiters
        self._marker = re.compile(r"(?m)^\s*\d+[\.)]?\s+")        # Number list markers
        self._bullet = re.compile(r"[●•▪▶▷]")                    # Bullet symbols
        self._rule = re.compile(r"(다$)|\b(is|are)\b|\b\w+ing\b") # Sentence validity rules

    def extract_keys(self, text: str, num_words: int = 15, num_phrases: int = 30) -> Dict[str, Any]:
        if not text or not text.strip():
            self.logger.warning("Empty input text.")
            return {"KeyWords": [], "KeyPhrases": []}

        pre = self._preprocess_text(text)
        kws = self.extract_keywords(pre, num_words)
        kps = self.extract_keyphrases(pre, num_phrases)
        return {"KeyWords": kws, "KeyPhrases": kps}

    def extract_keywords(self, text: str, topN: int = 15) -> List[str]:
        if not text or not text.strip():
            self.logger.warning("Empty input text.")
            return []

        pre = self._preprocess_text(text)
        tks = self._tokenize(pre, self.stopwords)
        return self._textrank_keywords(tks, topN)

    def extract_keyphrases(self, text: str, topN: int = 30) -> List[str]:
        if not text or not text.strip():
            self.logger.warning("Empty input text.")
            return []

        pre = self._preprocess_text(text)
        sents = self._sentence_split(pre)
        kps = self._textrank_keyphrases(sents, self.stopwords, topN)
        return [s for s in kps if s and len(s.strip()) > 10]


    def _load_stopwords(self) -> Set[str]:
        # Load Korean and English stopwords from stopwords-iso
        from stopwordsiso import stopwords as swiso
        ko, en = swiso("ko"), swiso("en")
        sw = set(ko) | set(en)
        self.logger.info("Loaded stopwords: ko=%d en=%d", len(ko), len(en))
        return sw

    def _preprocess_text(self, text: str) -> str:
        # Normalize whitespace and remove invalid bytes
        return (
            text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
                .encode("utf-8", "ignore").decode("utf-8")
                .strip()
        )

    def _tokenize(self, text: str, stopwords: Set[str]) -> List[str]:
        # Remove unwanted chars, lowercase, split, filter stopwords and short tokens
        tokens = self._noise.sub(" ", text).lower().split()
        return [t for t in tokens if len(t) > 1 and t not in stopwords]
    
    def _sentence_split(self, text: str) -> List[str]:
        # Split text into sentences and filter with rules
        cleaned = text.replace("\r", " ").replace("\n", ". ")
        cleaned = self._marker.sub(" ", cleaned)
        cleaned = self._bullet.sub(". ", cleaned)

        parts = self._split.split(cleaned)
        parts = [p.strip() for p in parts if p and p.strip()]   # Remove empty
        parts = [p for p in parts if self._rule.search(p)]      # Rule-based
        parts = [p for p in parts if len(p) > 10]               # Length filter

        seen, out = set(), []
        for s in parts:
            # remove duplicates
            if s not in seen:
                out.append(s)
                seen.add(s)
        return out

    def _textrank_keywords(self, tokens: List[str], topN: int = 15) -> List[str]:
        # Build co-occurrence graph
        if not tokens:
            return []
        idx: Dict[str, int] = {}
        uniq: List[str] = []
        for t in tokens:
            if t not in idx:
                idx[t] = len(uniq)
                uniq.append(t)
        n = len(uniq)
        if n == 0:
            return []

        window = 4
        M = [[0.0] * n for _ in range(n)]
        for i in range(len(tokens)):
            wi = idx[tokens[i]]
            for j in range(i + 1, min(i + window, len(tokens))):
                wj = idx[tokens[j]]
                M[wi][wj] += 1.0
                M[wj][wi] += 1.0

        # Run PageRank iterations
        score = [1.0] * n
        d = 0.85
        for _ in range(30):
            nxt = [0.0] * n
            row_sums = [sum(row) or 1.0 for row in M]
            for i in range(n):
                acc = 0.0
                for j in range(n):
                    mji = M[j][i]
                    if mji > 0.0:
                        acc += (mji / row_sums[j]) * score[j]
                nxt[i] = (1 - d) + d * acc
            score = nxt

        topN = min(topN, n)
        ranked_idx = sorted(range(n), key=lambda i: score[i], reverse=True)[:topN]
        return [uniq[i] for i in ranked_idx]

    def _textrank_keyphrases(self, sents: List[str], stopwords: Set[str], topN: int = 30) -> List[str]:
        # Build sentence similarity graph using Jaccard similarity
        n = len(sents)
        if n == 0:
            return []
        token_sets: List[Set[str]] = [set(self._tokenize(s, stopwords)) for s in sents]

        sim = [[0.0] * n for _ in range(n)]
        for i in range(n):
            sim[i][i] = 1.0
        for i in range(n):
            ai = token_sets[i]
            for j in range(i + 1, n):
                bj = token_sets[j]
                if not ai and not bj:
                    val = 0.0
                else:
                    inter = len(ai & bj)
                    uni = len(ai | bj) or 1
                    val = inter / uni
                sim[i][j] = val
                sim[j][i] = val

        # Run PageRank iterations
        score = [1.0] * n
        d = 0.85
        for _ in range(30):
            nxt = [0.0] * n
            row_sums = [(sum(row) - row[k]) or 1.0 for k, row in enumerate(sim)]
            for i in range(n):
                acc = 0.0
                row_sums_j = row_sums
                sim_col_i = [sim[j][i] for j in range(n)]
                for j in range(n):
                    if i != j:
                        sji = sim_col_i[j]
                        if sji > 0.0:
                            acc += (sji / row_sums_j[j]) * score[j]
                nxt[i] = (1 - d) + d * acc
            score = nxt

        topN = min(topN, n)
        ranked = sorted(range(n), key=lambda i: score[i], reverse=True)[:topN]
        return [sents[i] for i in ranked]

"""
Extract syntax/entity-coherence and expression-style features for HART TSV splits.

Outputs one NPZ per split:
    data/hart/linguistic_features/train.npz
    data/hart/linguistic_features/dev.npz
    data/hart/linguistic_features/test.npz

The content-side features use Stanza POS/dependency/NER when available.
Expression-side style features are mostly parser-independent, with POS ratios
filled from Stanza if it is enabled.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?")
SENT_RE = re.compile(r"[^.!?]+[.!?]*", re.MULTILINE)

UPOS_TAGS = [
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "SCONJ",
    "VERB",
]
DEPREL_TAGS = [
    "acl",
    "advcl",
    "advmod",
    "amod",
    "appos",
    "case",
    "cc",
    "ccomp",
    "compound",
    "conj",
    "det",
    "mark",
    "nmod",
    "nsubj",
    "obj",
    "obl",
    "root",
    "xcomp",
]
ENTITY_TYPES = [
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "NORP",
    "FAC",
    "PRODUCT",
    "EVENT",
    "WORK_OF_ART",
    "LAW",
    "DATE",
    "TIME",
    "MONEY",
    "PERCENT",
]
FUNCTION_WORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "because",
    "while",
    "although",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "by",
    "from",
    "as",
    "at",
    "that",
    "this",
    "these",
    "those",
    "it",
    "its",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
}
DISCOURSE_MARKERS = {
    "however",
    "therefore",
    "moreover",
    "furthermore",
    "nevertheless",
    "nonetheless",
    "meanwhile",
    "consequently",
    "instead",
    "also",
    "first",
    "second",
    "third",
    "finally",
    "overall",
    "in conclusion",
    "for example",
    "for instance",
    "as a result",
    "on the other hand",
}


SYNTAX_FEATURE_NAMES = [
    "sent_count",
    "token_count",
    "tokens_per_sent_mean",
    "tokens_per_sent_std",
    "tokens_per_sent_max",
    "tree_depth_mean",
    "tree_depth_std",
    "tree_depth_max",
    "dep_distance_mean",
    "dep_distance_std",
    "dep_distance_max",
    *[f"upos_ratio_{tag.lower()}" for tag in UPOS_TAGS],
    *[f"deprel_ratio_{tag}" for tag in DEPREL_TAGS],
]
ENTITY_FEATURE_NAMES = [
    "entity_mentions",
    "unique_entities",
    "entity_density",
    "unique_entity_ratio",
    "repeated_entity_ratio",
    "max_entity_chain_len",
    "mean_entity_chain_len",
    "sent_entity_overlap_mean",
    "sent_entity_overlap_std",
    "entity_sentence_span_mean",
    "entity_sentence_span_max",
    "top_entity_concentration",
    "first_sent_entity_ratio",
    "last_sent_entity_ratio",
    *[f"entity_type_ratio_{tag.lower()}" for tag in ENTITY_TYPES],
]
EXPRESSION_FEATURE_NAMES = [
    "char_count",
    "word_count",
    "unique_word_count",
    "type_token_ratio",
    "hapax_ratio",
    "avg_word_len",
    "word_len_std",
    "stopword_ratio",
    "discourse_marker_ratio",
    "punct_per_word",
    "comma_per_word",
    "semicolon_colon_per_word",
    "quote_paren_per_word",
    "question_exclaim_per_word",
    "digit_token_ratio",
    "uppercase_token_ratio",
    "repeated_unigram_ratio",
    "repeated_bigram_ratio",
    "repeated_trigram_ratio",
    "max_word_freq_ratio",
    "lexical_entropy",
    "sent_len_mean",
    "sent_len_std",
    "sent_len_cv",
    "sent_len_min",
    "sent_len_max",
    "burstiness",
    *[f"style_upos_ratio_{tag.lower()}" for tag in UPOS_TAGS],
]
CONTENT_FEATURE_NAMES = SYNTAX_FEATURE_NAMES + ENTITY_FEATURE_NAMES


def safe_div(num: float, denom: float) -> float:
    return float(num) / float(denom) if denom else 0.0


def summarize(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float32)
    return float(arr.mean()), float(arr.std()), float(arr.max())


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def word_tokens(text: str) -> list[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text)]


def sentence_chunks(text: str) -> list[str]:
    chunks = [chunk.strip() for chunk in SENT_RE.findall(text) if chunk.strip()]
    return chunks or ([text.strip()] if text.strip() else [])


def ngram_repetition(tokens: list[str], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return safe_div(repeated, len(grams))


def lexical_entropy(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    total = len(tokens)
    return float(-sum((count / total) * math.log(count / total + 1e-12) for count in counts.values()))


def tree_depth(words) -> int:
    heads = {int(word.id): int(word.head) for word in words if isinstance(word.id, int)}
    memo = {}

    def depth(node_id: int, visiting: set[int]) -> int:
        if node_id in memo:
            return memo[node_id]
        head = heads.get(node_id, 0)
        if head == 0 or head in visiting:
            memo[node_id] = 1
            return 1
        memo[node_id] = 1 + depth(head, visiting | {node_id})
        return memo[node_id]

    return max((depth(node_id, set()) for node_id in heads), default=0)


def sentence_entities(sentence, doc_entities: list[tuple[str, str]]) -> set[str]:
    text_norm = normalize_text(sentence.text)
    mentions = set()
    for ent_text, _ in doc_entities:
        ent_norm = normalize_text(ent_text)
        if ent_norm and ent_norm in text_norm:
            mentions.add(ent_norm)
    for word in sentence.words:
        if word.upos in {"NOUN", "PROPN"}:
            lemma = normalize_text(word.lemma or word.text)
            if len(lemma) > 2:
                mentions.add(lemma)
    return mentions


def extract_with_stanza(text: str, nlp) -> tuple[np.ndarray, dict]:
    doc = nlp(text)
    sent_lengths = []
    tree_depths = []
    dep_distances = []
    upos_counts = Counter()
    deprel_counts = Counter()
    token_count = 0

    for sentence in doc.sentences:
        words = [word for word in sentence.words if getattr(word, "upos", None) != "PUNCT"]
        sent_lengths.append(len(words))
        token_count += len(words)
        tree_depths.append(tree_depth(sentence.words))
        for word in sentence.words:
            if getattr(word, "upos", None):
                upos_counts[word.upos] += 1
            if getattr(word, "deprel", None):
                deprel_counts[word.deprel.split(":")[0]] += 1
            if isinstance(word.id, int) and int(word.head) > 0:
                dep_distances.append(abs(int(word.id) - int(word.head)))

    sent_count = len(doc.sentences)
    sent_mean, sent_std, sent_max = summarize(sent_lengths)
    depth_mean, depth_std, depth_max = summarize(tree_depths)
    dist_mean, dist_std, dist_max = summarize(dep_distances)
    total_words = max(1, token_count)

    syntax = [
        sent_count,
        token_count,
        sent_mean,
        sent_std,
        sent_max,
        depth_mean,
        depth_std,
        depth_max,
        dist_mean,
        dist_std,
        dist_max,
    ]
    syntax.extend([safe_div(upos_counts[tag], total_words) for tag in UPOS_TAGS])
    syntax.extend([safe_div(deprel_counts[tag], total_words) for tag in DEPREL_TAGS])

    doc_entities = [(ent.text, ent.type) for ent in doc.ents]
    entity_type_counts = Counter(ent_type for _, ent_type in doc_entities)
    sent_entity_sets = [sentence_entities(sentence, doc_entities) for sentence in doc.sentences]
    entity_to_sents = defaultdict(set)
    for sent_idx, mentions in enumerate(sent_entity_sets):
        for mention in mentions:
            entity_to_sents[mention].add(sent_idx)

    mention_counts = Counter()
    for mentions in sent_entity_sets:
        mention_counts.update(mentions)
    entity_mentions = sum(mention_counts.values())
    unique_entities = len(mention_counts)
    repeated_entities = sum(1 for count in mention_counts.values() if count > 1)
    chain_lengths = list(mention_counts.values())

    overlaps = []
    for left, right in zip(sent_entity_sets, sent_entity_sets[1:]):
        overlaps.append(safe_div(len(left & right), len(left | right)))
    overlap_mean, overlap_std, _ = summarize(overlaps)

    spans = []
    for sent_ids in entity_to_sents.values():
        if sent_ids:
            spans.append(max(sent_ids) - min(sent_ids) + 1)
    span_mean, _, span_max = summarize(spans)

    first_count = len(sent_entity_sets[0]) if sent_entity_sets else 0
    last_count = len(sent_entity_sets[-1]) if sent_entity_sets else 0
    max_chain = max(chain_lengths, default=0)
    mean_chain = float(np.mean(chain_lengths)) if chain_lengths else 0.0
    entity = [
        entity_mentions,
        unique_entities,
        safe_div(entity_mentions, total_words),
        safe_div(unique_entities, entity_mentions),
        safe_div(repeated_entities, unique_entities),
        max_chain,
        mean_chain,
        overlap_mean,
        overlap_std,
        span_mean,
        span_max,
        safe_div(max_chain, entity_mentions),
        safe_div(first_count, unique_entities),
        safe_div(last_count, unique_entities),
    ]
    total_named_entities = max(1, len(doc_entities))
    entity.extend([safe_div(entity_type_counts[tag], total_named_entities) for tag in ENTITY_TYPES])

    parser_state = {
        "upos_counts": upos_counts,
        "token_count": total_words,
        "sent_lengths": sent_lengths,
    }
    return np.asarray(syntax + entity, dtype=np.float32), parser_state


def extract_without_stanza(text: str) -> tuple[np.ndarray, dict]:
    tokens = word_tokens(text)
    sentences = sentence_chunks(text)
    lengths = [len(word_tokens(sent)) for sent in sentences]
    sent_mean, sent_std, sent_max = summarize(lengths)
    syntax = [
        len(sentences),
        len(tokens),
        sent_mean,
        sent_std,
        sent_max,
        *([0.0] * (len(SYNTAX_FEATURE_NAMES) - 5)),
    ]
    entity = [0.0] * len(ENTITY_FEATURE_NAMES)
    parser_state = {
        "upos_counts": Counter(),
        "token_count": max(1, len(tokens)),
        "sent_lengths": lengths,
    }
    return np.asarray(syntax + entity, dtype=np.float32), parser_state


def extract_expression_features(text: str, parser_state: dict) -> np.ndarray:
    tokens = word_tokens(text)
    token_count = len(tokens)
    unique = set(tokens)
    counts = Counter(tokens)
    lengths = [len(token) for token in tokens]
    hapax = sum(1 for count in counts.values() if count == 1)
    sentences = sentence_chunks(text)
    sent_lengths = [len(word_tokens(sent)) for sent in sentences]
    sent_mean, sent_std, sent_max = summarize(sent_lengths)
    sent_min = float(min(sent_lengths)) if sent_lengths else 0.0
    burstiness = safe_div(sent_std - sent_mean, sent_std + sent_mean) if sent_mean or sent_std else 0.0
    lower_text = text.lower()
    discourse_hits = 0
    for marker in DISCOURSE_MARKERS:
        discourse_hits += lower_text.count(marker)

    values = [
        len(text),
        token_count,
        len(unique),
        safe_div(len(unique), token_count),
        safe_div(hapax, token_count),
        float(np.mean(lengths)) if lengths else 0.0,
        float(np.std(lengths)) if lengths else 0.0,
        safe_div(sum(1 for token in tokens if token in FUNCTION_WORDS), token_count),
        safe_div(discourse_hits, max(1, len(sentences))),
        safe_div(sum(1 for char in text if char in ".,;:!?()[]{}\"'"), token_count),
        safe_div(text.count(","), token_count),
        safe_div(text.count(";") + text.count(":"), token_count),
        safe_div(sum(text.count(char) for char in "\"'()[]{}"), token_count),
        safe_div(text.count("?") + text.count("!"), token_count),
        safe_div(sum(1 for token in tokens if any(char.isdigit() for char in token)), token_count),
        safe_div(sum(1 for token in re.findall(r"\b[A-Z]{2,}\b", text)), token_count),
        ngram_repetition(tokens, 1),
        ngram_repetition(tokens, 2),
        ngram_repetition(tokens, 3),
        safe_div(max(counts.values(), default=0), token_count),
        lexical_entropy(tokens),
        sent_mean,
        sent_std,
        safe_div(sent_std, sent_mean),
        sent_min,
        sent_max,
        burstiness,
    ]
    upos_counts = parser_state.get("upos_counts", Counter())
    parser_tokens = parser_state.get("token_count", max(1, token_count))
    values.extend([safe_div(upos_counts[tag], parser_tokens) for tag in UPOS_TAGS])
    return np.asarray(values, dtype=np.float32)


def read_tsv(path: Path) -> tuple[list[str], list[str]]:
    texts = []
    labels = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            texts.append(row["text"].strip())
            labels.append(row["label"].strip().upper())
    return texts, labels


def load_stanza_pipeline(args):
    if args.no_stanza:
        return None
    import stanza

    kwargs = {
        "lang": "en",
        "processors": args.processors,
        "download_method": None,
        "use_gpu": args.use_gpu,
        "verbose": True,
    }
    if args.stanza_dir:
        kwargs["dir"] = args.stanza_dir
    return stanza.Pipeline(**kwargs)


def extract_split(split: str, args, nlp) -> None:
    in_path = Path(args.data_dir) / f"{split}.tsv"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split}.npz"
    partial_path = out_dir / f"{split}.partial.npz"

    texts, labels = read_tsv(in_path)
    n = len(texts)
    content = np.zeros((n, len(CONTENT_FEATURE_NAMES)), dtype=np.float32)
    expression = np.zeros((n, len(EXPRESSION_FEATURE_NAMES)), dtype=np.float32)
    success = np.zeros(n, dtype=np.bool_)
    processed = np.zeros(n, dtype=np.bool_)

    if partial_path.exists() and not args.overwrite:
        partial = np.load(partial_path, allow_pickle=False)
        if partial["content_features"].shape == content.shape:
            content[:] = partial["content_features"]
            expression[:] = partial["expression_features"]
            success[:] = partial["success"]
            processed[:] = partial["processed"]

    def save_partial():
        np.savez_compressed(
            partial_path,
            content_features=content,
            expression_features=expression,
            labels=np.asarray(labels),
            success=success,
            processed=processed,
            content_feature_names=np.asarray(CONTENT_FEATURE_NAMES),
            expression_feature_names=np.asarray(EXPRESSION_FEATURE_NAMES),
        )

    for idx, text in enumerate(tqdm(texts, desc=f"extract {split}", dynamic_ncols=True)):
        if processed[idx] and not args.overwrite:
            continue
        try:
            if nlp is None:
                content_vec, parser_state = extract_without_stanza(text)
            else:
                content_vec, parser_state = extract_with_stanza(text, nlp)
            expression_vec = extract_expression_features(text, parser_state)
            content[idx] = np.nan_to_num(content_vec, nan=0.0, posinf=0.0, neginf=0.0)
            expression[idx] = np.nan_to_num(expression_vec, nan=0.0, posinf=0.0, neginf=0.0)
            success[idx] = True
        except Exception as exc:
            if not args.keep_going:
                raise
            print(f"[WARN] {split}[{idx}] failed: {exc}")
        processed[idx] = True
        if args.save_every and (idx + 1) % args.save_every == 0:
            save_partial()

    np.savez_compressed(
        out_path,
        content_features=content,
        expression_features=expression,
        labels=np.asarray(labels),
        success=success,
        content_feature_names=np.asarray(CONTENT_FEATURE_NAMES),
        expression_feature_names=np.asarray(EXPRESSION_FEATURE_NAMES),
        metadata=json.dumps(
            {
                "stanza": nlp is not None,
                "processors": args.processors if nlp is not None else None,
                "content_feature_dim": len(CONTENT_FEATURE_NAMES),
                "expression_feature_dim": len(EXPRESSION_FEATURE_NAMES),
            },
            ensure_ascii=False,
        ),
    )
    if partial_path.exists():
        partial_path.unlink()
    print(f"Saved {out_path}  content={content.shape} expression={expression.shape} success={success.sum()}/{n}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/hart")
    parser.add_argument("--output_dir", default="data/hart/linguistic_features")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    parser.add_argument("--stanza_dir", default=None)
    parser.add_argument("--processors", default="tokenize,pos,lemma,depparse,ner")
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--no_stanza", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep_going", action="store_true")
    parser.add_argument("--save_every", type=int, default=200)
    args = parser.parse_args()

    nlp = load_stanza_pipeline(args)
    for split in args.splits:
        extract_split(split, args, nlp)


if __name__ == "__main__":
    main()

"""Create content-side entity/keyword text inputs aligned to HART TSV splits."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path


WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'_-]*|\d+(?:\.\d+)?")
SENT_RE = re.compile(r"[^.!?]+[.!?]*", re.MULTILINE)
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "because", "while", "although",
    "of", "to", "in", "on", "for", "with", "by", "from", "as", "at", "that",
    "this", "these", "those", "it", "its", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "not", "can",
    "could", "would", "should", "may", "might", "will", "there", "their", "they",
    "them", "he", "she", "his", "her", "you", "your", "we", "our", "i",
}


def sentence_chunks(text: str) -> list[str]:
    chunks = [chunk.strip() for chunk in SENT_RE.findall(text) if chunk.strip()]
    return chunks or ([text.strip()] if text.strip() else [])


def raw_tokens(text: str) -> list[str]:
    return [match.group(0) for match in WORD_RE.finditer(text)]


def normalized(token: str) -> str:
    return token.lower().strip("_-'")


def sentence_entities(sentence: str) -> list[str]:
    tokens = raw_tokens(sentence)
    entities: list[str] = []
    phrase: list[str] = []
    for token in tokens:
        norm = normalized(token)
        is_name_like = token[:1].isupper() and len(norm) > 2 and norm not in STOPWORDS
        if is_name_like:
            phrase.append(norm)
        else:
            if phrase:
                entities.append(" ".join(phrase))
                phrase = []
    if phrase:
        entities.append(" ".join(phrase))
    for token in tokens:
        norm = normalized(token)
        if len(norm) >= 6 and norm not in STOPWORDS and not norm.isdigit():
            entities.append(norm)
    return entities


def entity_text(text: str, max_entities: int = 48, max_chain_sentences: int = 18) -> str:
    sentences = sentence_chunks(text)
    per_sentence = [sentence_entities(sentence) for sentence in sentences]
    counts = Counter(entity for items in per_sentence for entity in items)
    top_entities = [entity for entity, _ in counts.most_common(max_entities)]
    if not top_entities:
        return "Entities: none."
    top_set = set(top_entities)
    chain_parts = []
    for idx, items in enumerate(per_sentence[:max_chain_sentences], 1):
        seen = []
        for entity in items:
            if entity in top_set and entity not in seen:
                seen.append(entity)
        if seen:
            chain_parts.append(f"s{idx}: " + ", ".join(seen[:6]))
    return (
        "Entities: "
        + "; ".join(top_entities)
        + ". Entity chain: "
        + " | ".join(chain_parts)
    )


def process_split(split: str, args) -> None:
    in_path = Path(args.data_dir) / f"{split}.tsv"
    out_path = Path(args.output_dir) / f"{split}.tsv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(in_path, encoding="utf-8", newline="") as f_in, open(
        out_path, "w", encoding="utf-8", newline=""
    ) as f_out:
        reader = csv.DictReader(f_in, delimiter="\t")
        writer = csv.DictWriter(f_out, fieldnames=["content_text"], delimiter="\t")
        writer.writeheader()
        count = 0
        for row in reader:
            writer.writerow(
                {
                    "content_text": entity_text(
                        row["text"],
                        max_entities=args.max_entities,
                        max_chain_sentences=args.max_chain_sentences,
                    )
                }
            )
            count += 1
    print(f"Wrote {out_path} rows={count}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/hart_race")
    parser.add_argument("--output_dir", default="data/hart_race/entity_text_inputs")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    parser.add_argument("--max_entities", type=int, default=48)
    parser.add_argument("--max_chain_sentences", type=int, default=18)
    args = parser.parse_args()
    for split in args.splits:
        process_split(split, args)


if __name__ == "__main__":
    main()

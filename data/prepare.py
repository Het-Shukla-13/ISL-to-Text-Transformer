"""Decide once which clips are for training, validation and testing."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from data.tokenizer import Tokenizer, clean_text


def read_sentences(csv_path):
    """{uid: cleaned sentence}, without the empty ones."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = {row["uid"].strip(): clean_text(row["text"] or "") for row in csv.DictReader(f)}
    # A sentence needs at least one letter or digit.
    return {uid: text for uid, text in rows.items() if any(ch.isalnum() for ch in text)}


def video_of(uid):
    """'1782bea75c7d-7' -> '1782bea75c7d': the clips of one video share this."""
    return re.sub(r"-\d+$", "", uid)


def split_of(video, seed):
    """80/10/10. Depends only on the video's name, so it can never change by accident."""
    number = int(hashlib.sha256(f"{seed}:{video}".encode()).hexdigest(), 16) % 100
    return "train" if number < 80 else "val" if number < 90 else "test"


def prepare(csv_path, meta_dir, config):
    """Write split.csv, tokenizer.json and summary.json."""
    meta_dir = Path(meta_dir)
    meta_dir.mkdir(parents=True, exist_ok=True)
    sentences = read_sentences(csv_path)
    rows = [(uid, video_of(uid), split_of(video_of(uid), config.seed), text)
            for uid, text in sorted(sentences.items())]
    train_text = [text for _, _, split, text in rows if split == "train"]
    seen = set(train_text)

    tokenizer = Tokenizer.train(train_text, config.vocab_size)
    tokenizer.save(meta_dir / "tokenizer.json")
    with open(meta_dir / "split.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "video", "split", "seen_in_train", "text"])
        writer.writerows((u, v, s, int(t in seen), t) for u, v, s, t in rows)

    summary = {"clips": Counter(r[2] for r in rows),
               "videos": Counter(s for _, s in {(r[1], r[2]) for r in rows}),
               "sentences_also_in_train": Counter(r[2] for r in rows if r[2] != "train" and r[3] in seen),
               "vocabulary": len(tokenizer),
               "train_sentences_too_long": sum(
                   len(tokenizer.encode(t)) > config.max_tokens for t in train_text)}
    (meta_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_split(meta_dir, split):
    """{uid: {"text", "video", "seen"}} for train, val or test."""
    with open(Path(meta_dir) / "split.csv", newline="", encoding="utf-8") as f:
        return {r["uid"]: {"text": r["text"], "video": r["video"], "seen": r["seen_in_train"] == "1"}
                for r in csv.DictReader(f) if r["split"] == split}

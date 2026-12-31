"""Translate clips without showing the answers, and score the result."""
import json
import random
from pathlib import Path

import torch

from config import Config
from data.dataset import (ClipDataset, list_clips, make_loader, ordered_batches, same_video_poses,
                          swapped_poses)
from data.tokenizer import BOS, EOS, PAD, Tokenizer
from model import SignTranslator


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def greedy_search(model, poses, pose_mask, max_tokens):
    """Always take the best next piece. Returns (clips, pieces)."""
    memory, memory_mask = model.encode(poses, pose_mask)
    written = torch.full((len(poses), 1), BOS, device=poses.device)
    done = torch.zeros(len(poses), dtype=torch.bool, device=poses.device)
    while written.size(1) < max_tokens and not done.all():
        scores = model.decode(written, memory, memory_mask)[:, -1].float()
        scores[:, [PAD, BOS]] = float("-inf")
        best = scores.argmax(-1).masked_fill(done, PAD)     # finished sentences stay finished
        written = torch.cat([written, best[:, None]], dim=1)
        done |= best == EOS
    return written


@torch.no_grad()
def beam_search(model, poses, pose_mask, max_tokens, beam_size=4):
    """Keep the few best unfinished sentences instead of one, and pick the best at the end."""
    B, K = len(poses), beam_size
    memory, memory_mask = model.encode(poses, pose_mask)
    memory = memory.repeat_interleave(K, 0)
    memory_mask = memory_mask.repeat_interleave(K, 0)
    written = torch.full((B * K, 1), BOS, device=poses.device)
    done = torch.zeros(B * K, dtype=torch.bool, device=poses.device)
    # All beams start equal, so only the first may continue at step one.
    totals = torch.full((B, K), float("-inf"), device=poses.device)
    totals[:, 0] = 0
    first_beam = torch.arange(B, device=poses.device)[:, None] * K

    while written.size(1) < max_tokens and not done.all():
        scores = model.decode(written, memory, memory_mask)[:, -1].float()
        scores[:, [PAD, BOS]] = float("-inf")
        scores = scores.log_softmax(-1)
        scores[done] = float("-inf")
        scores[done, PAD] = 0                               # finished: add nothing
        V = scores.size(-1)
        totals, choice = (totals[..., None] + scores.view(B, K, V)).view(B, -1).topk(K)
        beam = (first_beam + choice // V).view(-1)
        piece = (choice % V).view(-1)
        written = torch.cat([written[beam], piece[:, None]], dim=1)
        done = done[beam] | (piece == EOS)

    # Longer sentences collect more penalty, so compare the average per piece.
    lengths = (written[:, 1:] != PAD).sum(1).view(B, K)
    best = (totals / lengths).argmax(1)
    return written.view(B, K, -1)[torch.arange(B, device=poses.device), best]


def translate_clips(model, clips, tokenizer, config, device, beam_size=1, pose_from=None):
    """Sentences for the clips, in the same order as the clips."""
    model.eval()
    batches = ordered_batches(clips, config.batch_size)
    loader = make_loader(ClipDataset(clips, tokenizer, config, pose_from=pose_from), batches, config)
    result = [""] * len(clips)
    for numbers, (poses, pose_mask, _) in zip(batches, loader):
        poses, pose_mask = poses.to(device), pose_mask.to(device)
        if beam_size == 1:
            written = greedy_search(model, poses, pose_mask, config.max_tokens)
        else:
            written = beam_search(model, poses, pose_mask, config.max_tokens, beam_size)
        for i, ids in zip(numbers, written.tolist()):
            result[i] = tokenizer.decode(ids)
    return result


def score(predictions, references):
    """BLEU-1 to BLEU-4 and ROUGE-L (higher is better), WER (lower is better). All in percent."""
    from jiwer import wer
    from rouge_score.rouge_scorer import RougeScorer
    from sacrebleu.metrics import BLEU
    scores = {f"bleu{n}": BLEU(max_ngram_order=n).corpus_score(predictions, [references]).score
              for n in (1, 2, 3, 4)}
    rouge = RougeScorer(["rougeL"])
    scores["rougeL"] = 100 * sum(rouge.score(r, p)["rougeL"].fmeasure
                                 for p, r in zip(predictions, references)) / len(references)
    scores["wer"] = 100 * wer(references, predictions)
    return {name: round(value, 2) for name, value in scores.items()}


def load_model(run_dir, device=None):
    """The best model of a run, with its settings and tokenizer."""
    device = device or pick_device()
    saved = torch.load(Path(run_dir) / "best.pt", map_location=device)
    config = Config(**saved["config"])
    tokenizer = Tokenizer.load(Path(run_dir) / "tokenizer.json")
    model = SignTranslator(config, len(tokenizer)).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), tokenizer, config, device


def evaluate(run_dir, data_dirs, meta_dir, out_dir, split="val", beam_size=1,
             swap_poses=False, limit=None, repeat_test=False):
    """Score a run and save every prediction as JSON.

    swap_poses: False for the real poses; True for poses from another video;
    "same_video" for poses from another clip of the same video. That one also scores
    the real poses of exactly the same clips, as "real_poses", for a fair comparison.
    """
    if swap_poses not in (False, True, "same_video"):
        raise ValueError(f"swap_poses must be False, True or 'same_video', not {swap_poses!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ending = {False: "", True: "_swapped", "same_video": "_samevideo"}[swap_poses]
    path = out_dir / f"{split}_beam{beam_size}{ending}.json"
    if split == "test" and path.exists() and not repeat_test:
        raise RuntimeError(f"{path.name} already exists. The test set is for one final check; "
                           "make decisions on 'val'. Pass repeat_test=True if you are sure.")

    model, tokenizer, config, device = load_model(run_dir)
    clips = list_clips(data_dirs, meta_dir, split)
    if limit is not None and limit < len(clips):
        clips = random.Random(config.seed).sample(clips, limit)
    real = None
    if swap_poses == "same_video":
        partners = same_video_poses(clips)
        keep = [i for i, p in enumerate(partners) if p is not None]
        if not keep:
            raise ValueError("no video has two clips with different sentences")
        number = {old: new for new, old in enumerate(keep)}   # partners are always kept too
        pose_from = [number[partners[i]] for i in keep]
        clips = [clips[i] for i in keep]
        real = translate_clips(model, clips, tokenizer, config, device, beam_size)
    else:
        pose_from = swapped_poses(clips) if swap_poses else None
    predictions = translate_clips(model, clips, tokenizer, config, device, beam_size, pose_from)

    references = [c.text for c in clips]
    report = {"split": split, "beam_size": beam_size, "swapped_poses": swap_poses,
              "clips": len(clips), "all": score(predictions, references)}
    if real is not None:
        report["real_poses"] = score(real, references)
    new = [i for i, c in enumerate(clips) if not c.seen]
    report["clips_with_new_sentences"] = len(new)
    if new:
        report["new_sentences"] = score([predictions[i] for i in new], [references[i] for i in new])
    details = [{"uid": c.uid, "correct": c.text, "model": p} for c, p in zip(clips, predictions)]
    if real is not None:
        for row, sentence in zip(details, real):
            row["model_with_real_poses"] = sentence
    path.write_text(json.dumps({**report, "predictions": details}, indent=1, ensure_ascii=False))
    return report


def show_examples(path, count=50, seed=0):
    """Print random predictions to judge by eye."""
    details = json.loads(Path(path).read_text())["predictions"]
    for row in random.Random(seed).sample(details, min(count, len(details))):
        print(f"correct: {row['correct']}\nmodel:   {row['model']}\n")

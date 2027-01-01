"""Train the model, survive Kaggle's session limits, and keep the best version."""
import hashlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from data.dataset import ClipDataset, list_clips, make_loader, ordered_batches, training_batches
from data.tokenizer import PAD, Tokenizer
from evaluate import pick_device, score, translate_clips
from model import SignTranslator

SAVE_EVERY_MINUTES = 15


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def learning_rate(step, config):
    """Rise steadily during the warmup, then fall slowly."""
    step = max(step, 1)
    return config.learning_rate * min(step / config.warmup_steps, math.sqrt(config.warmup_steps / step))


def make_optimizer(model, config):
    """Weight decay only for real weight matrices, not for biases, norms and word vectors."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.dim() > 1 and "word_embedding" not in name else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": config.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=config.learning_rate)


def batch_loss(model, batch, device, label_smoothing=0.0):
    """Average surprise per word piece, and how many pieces there were."""
    poses, pose_mask, tokens = (x.to(device, non_blocking=True) for x in batch)
    # Mixed precision: half-size numbers where that is safe, for speed.
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        scores = model(poses, pose_mask, tokens[:, :-1])
    target = tokens[:, 1:]
    loss = F.cross_entropy(scores.float().flatten(0, 1), target.flatten(),
                           ignore_index=PAD, label_smoothing=label_smoothing)
    return loss, int((target != PAD).sum())


class Learner:
    """The model with everything needed to take one training step."""

    def __init__(self, model, config, device):
        self.model, self.config, self.device = model, config, device
        self.optimizer = make_optimizer(model, config)
        self.scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        self.step = 0

    def learn(self, batch):
        self.step += 1
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate(self.step, self.config)
        loss, pieces = batch_loss(self.model, batch, self.device, self.config.label_smoothing)
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"the loss became {value} at step {self.step}")
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return value, pieces

    def state(self):
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(), "step": self.step,
                "random": torch.get_rng_state(), "random_gpu": torch.cuda.get_rng_state_all()}

    def restore(self, state):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        torch.set_rng_state(state["random"].cpu())
        if len(state["random_gpu"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([r.cpu() for r in state["random_gpu"]])


def save_safely(state, path):
    """Write next to the file, then swap, so a crash never leaves half a checkpoint."""
    temporary = f"{path}.tmp"
    torch.save(state, temporary)
    os.replace(temporary, path)


@torch.no_grad()
def validation_loss(model, clips, tokenizer, config, device):
    model.eval()
    loader = make_loader(ClipDataset(clips, tokenizer, config),
                         ordered_batches(clips, config.batch_size), config)
    total = count = 0
    for batch in loader:
        loss, pieces = batch_loss(model, batch, device)
        total += loss.item() * pieces
        count += pieces
    return total / count


def train(config, data_dirs, meta_dir, run_dir, resume_from=None, max_hours=None, limit_clips=None):
    """Train until validation stops improving, or pause when max_hours is reached.

    To continue a paused run, call this again with the same settings. If run_dir
    is empty, resume_from can point to the run folder of an earlier session.
    """
    started = last_save = time.time()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if resume_from is not None and not (run_dir / "last.pt").exists():
        if not (Path(resume_from) / "last.pt").exists():
            raise FileNotFoundError(f"no last.pt in {resume_from}")
        shutil.copytree(resume_from, run_dir, dirs_exist_ok=True)

    tokenizer = Tokenizer.load(Path(meta_dir) / "tokenizer.json")
    train_clips = list_clips(data_dirs, meta_dir, "train")[:limit_clips]
    val_clips = list_clips(data_dirs, meta_dir, "val")
    bleu_clips = random.Random(config.seed).sample(val_clips, min(config.bleu_clips, len(val_clips)))

    set_seed(config.seed)
    device = pick_device()
    model = SignTranslator(config, len(tokenizer)).to(device)
    learner = Learner(model, config, device)
    # The position inside an epoch only makes sense for exactly the same data.
    data_id = hashlib.sha256(repr([(c.uid, c.text) for c in train_clips]).encode()).hexdigest()
    progress = {"epoch": 0, "batch": 0, "loss_sum": 0.0, "pieces": 0,
                "best": float("inf"), "bad_epochs": 0, "finished": False}

    if (run_dir / "last.pt").exists():
        saved = torch.load(run_dir / "last.pt", map_location=device)
        # These may change between sessions without changing what is learned.
        harmless = {"num_workers", "max_epochs", "patience"}
        # A setting added after the run started counts as its default value.
        defaults = asdict(Config())
        changed = {k for k, v in asdict(config).items() if saved["config"].get(k, defaults[k]) != v} - harmless
        if changed or saved["data_id"] != data_id:
            raise ValueError("cannot continue this run: "
                             + (f"settings changed: {sorted(changed)}" if changed else "the data changed")
                             + ". Use a new run_dir for a new run.")
        learner.restore(saved)
        progress = saved["progress"]
        print(f"Continuing at epoch {progress['epoch'] + 1}, batch {progress['batch']}")
    else:
        config.save(run_dir / "config.json")
        shutil.copy(Path(meta_dir) / "tokenizer.json", run_dir / "tokenizer.json")
        print(f"{len(train_clips):,} training clips, {len(val_clips):,} validation clips, "
              f"{sum(p.numel() for p in model.parameters()):,} weights, on {device}")

    def save_last():
        save_safely({**learner.state(), "progress": progress, "config": asdict(config),
                     "data_id": data_id}, run_dir / "last.pt")

    while not progress["finished"] and progress["epoch"] < config.max_epochs:
        epoch = progress["epoch"]
        batches = training_batches(train_clips, config, epoch)
        loader = make_loader(ClipDataset(train_clips, tokenizer, config, epoch=epoch),
                             batches[progress["batch"]:], config)
        model.train()
        for batch in loader:
            loss, pieces = learner.learn(batch)
            progress["batch"] += 1
            progress["loss_sum"] += loss * pieces
            progress["pieces"] += pieces
            now = time.time()
            if max_hours is not None and now - started > max_hours * 3600:
                save_last()
                print(f"Paused in epoch {epoch + 1} at batch {progress['batch']} of {len(batches)}")
                return "paused"
            if now - last_save > SAVE_EVERY_MINUTES * 60:
                save_last()
                last_save = now
                print(f"  epoch {epoch + 1}, batch {progress['batch']} of {len(batches)}, "
                      f"loss {progress['loss_sum'] / progress['pieces']:.3f}", flush=True)

        val = validation_loss(model, val_clips, tokenizer, config, device)
        predictions = translate_clips(model, bleu_clips, tokenizer, config, device)
        row = {"epoch": epoch + 1, "step": learner.step,
               "train_loss": round(progress["loss_sum"] / progress["pieces"], 4), "val_loss": round(val, 4),
               **score(predictions, [c.text for c in bleu_clips]),
               "examples": [{"correct": c.text, "model": p}
                            for c, p in zip(bleu_clips[:5], predictions)]}
        improved = val < progress["best"]
        if improved:
            progress["best"], progress["bad_epochs"] = val, 0
            save_safely({"model": model.state_dict(), "config": asdict(config), "epoch": epoch + 1},
                        run_dir / "best.pt")
        else:
            progress["bad_epochs"] += 1
        progress.update(epoch=epoch + 1, batch=0, loss_sum=0.0, pieces=0,
                        finished=progress["bad_epochs"] >= config.patience)
        with open(run_dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        save_last()
        last_save = time.time()
        print(f"epoch {row['epoch']:3}  train {row['train_loss']:.3f}  val {val:.3f}  "
              f"BLEU-4 {row['bleu4']:.2f}  ROUGE-L {row['rougeL']:.2f}{'  best' if improved else ''}\n"
              f"    correct: {row['examples'][0]['correct']}\n"
              f"    model:   {row['examples'][0]['model']}", flush=True)
    print("Training is finished.")
    return "finished"


def memorize(config, data_dirs, meta_dir, clips=100, steps=2000):
    """Can the model learn a few clips by heart? If not, something is broken.

    Returns the share of clips whose sentence it writes exactly, without help.
    """
    config = replace(config, dropout=0.0, label_smoothing=0.0, use_augmentation=False,
                     warmup_steps=100, learning_rate=1e-3, num_workers=0)
    set_seed(config.seed)
    device = pick_device()
    tokenizer = Tokenizer.load(Path(meta_dir) / "tokenizer.json")
    # Different sentences, so guessing a common one does not help.
    chosen = list({c.text: c for c in list_clips(data_dirs, meta_dir, "train")}.values())[:clips]
    model = SignTranslator(config, len(tokenizer)).to(device)
    learner = Learner(model, config, device)
    epoch = 0
    while learner.step < steps:
        model.train()
        batches = training_batches(chosen, config, epoch)
        total, count = 0.0, 0
        for batch in make_loader(ClipDataset(chosen, tokenizer, config), batches, config):
            value, pieces = learner.learn(batch)
            total, count = total + value * pieces, count + pieces
        loss = total / count  # over all clips, so one easy batch cannot end it early
        epoch += 1
        if epoch % 50 == 0:
            print(f"step {learner.step}: loss {loss:.4f}", flush=True)
        if loss < 0.005:
            break
    predictions = translate_clips(model, chosen, tokenizer, config, device)
    limit = config.max_tokens
    correct = [p == tokenizer.decode(tokenizer.encode(c.text, limit)) for p, c in zip(predictions, chosen)]
    share = sum(correct) / len(correct)
    print(f"{share:.0%} of {len(chosen)} sentences written exactly")
    for c, p in list(zip(chosen, predictions))[:3]:
        print(f"    correct: {c.text}\n    model:   {p}")
    return share

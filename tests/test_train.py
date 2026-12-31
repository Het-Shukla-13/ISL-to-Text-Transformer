import json
from dataclasses import replace

import numpy as np
import pytest
import torch

import train as training
from conftest import tiny_config
from data.dataset import (Clip, ClipDataset, collate, list_clips, make_loader, ordered_batches,
                          same_video_poses, swapped_poses, training_batches)
from data.pose import PARTS, build_features
from data.tokenizer import BOS, EOS, PAD, Tokenizer
from evaluate import beam_search, evaluate, greedy_search, score
from fake import fake_clip
from model import SignTranslator


def load(small_data, split="train"):
    return (list_clips([small_data["poses"]], small_data["meta"], split),
            Tokenizer.load(small_data["meta"] / "tokenizer.json"))


def test_batches_cover_every_clip_once_and_change_each_epoch(small_data):
    clips, _ = load(small_data)
    config = tiny_config()
    first, again, second = (training_batches(clips, config, e) for e in (0, 0, 1))
    assert first == again != second
    assert sorted(i for b in first for i in b) == list(range(len(clips)))


def test_batch_is_padded_and_matches_its_sentence(small_data):
    clips, tokenizer = load(small_data)
    config = tiny_config()
    batch = ordered_batches(clips, 8)[-1]
    poses, mask, tokens = collate([ClipDataset(clips, tokenizer, config)[i] for i in batch])
    assert mask.sum(1).tolist() == [clips[i].frames for i in batch]
    assert (poses[~mask] == 0).all() and poses.dtype == torch.float32
    assert [tokenizer.decode(t) for t in tokens] == [clips[i].text for i in batch]


def test_augmentation_changes_clips_but_not_missing_hands():
    points, detected = fake_clip(40)
    detected[:, 1] = False
    config = tiny_config()
    plain = build_features(points, detected, config)
    changed = build_features(points, detected, config, np.random.default_rng(1))
    same = build_features(points, detected, config, np.random.default_rng(1))
    np.testing.assert_array_equal(changed, same)
    assert changed.dtype == np.float32
    assert changed.shape != plain.shape or not np.allclose(changed, plain)
    assert (changed[:, PARTS["left_hand"]] == 0).all()


def test_augmentation_is_only_used_with_an_epoch(small_data):
    clips, tokenizer = load(small_data)
    config = tiny_config(use_augmentation=True)
    plain = ClipDataset(clips, tokenizer, tiny_config())[0][0]
    assert torch.equal(ClipDataset(clips, tokenizer, config)[0][0], plain)
    changed = ClipDataset(clips, tokenizer, config, epoch=0)[0][0]
    assert changed.shape != plain.shape or not torch.equal(changed, plain)


def test_swapped_poses_come_from_another_video(small_data):
    clips, _ = load(small_data)
    for i, other in enumerate(swapped_poses(clips)):
        assert clips[i].video != clips[other].video


def test_same_video_poses_come_from_another_sentence_of_that_video(small_data):
    clips, _ = load(small_data)
    partners = same_video_poses(clips)
    assert all(p is not None for p in partners)
    for i, other in enumerate(partners):
        assert other != i
        assert clips[i].video == clips[other].video and clips[i].text != clips[other].text


def test_same_video_poses_pick_the_closest_length_and_skip_lonely_clips():
    def clip(uid, video, text, frames):
        return Clip(uid=uid, video=video, text=text, seen=False, chunk="c", start=0, frames=frames)
    clips = [clip("a-1", "a", "one", 10), clip("a-2", "a", "two", 30), clip("a-3", "a", "three", 12),
             clip("a-4", "a", "one", 11), clip("b-1", "b", "alone", 10),
             clip("c-1", "c", "same", 5), clip("c-2", "c", "same", 6)]
    # a-4 has the same sentence as a-1, so a-1 must not get its poses.
    assert same_video_poses(clips) == [2, 2, 3, 2, None, None, None]


def test_loading_with_workers_gives_the_same_batches(small_data):
    clips, tokenizer = load(small_data)
    batches = ordered_batches(clips, 32)
    loaders = [make_loader(ClipDataset(clips, tokenizer, tiny_config()), batches, tiny_config(num_workers=n))
               for n in (0, 1)]
    for a, b in zip(*loaders):
        assert all(torch.equal(x, y) for x, y in zip(a, b))


class FixedModel:
    """Scores depend only on the pieces so far, so the best sentence can be found by trying all."""

    def __init__(self, vocabulary, seed):
        self.table = torch.randn(vocabulary, vocabulary, generator=torch.Generator().manual_seed(seed)) * 2

    def encode(self, poses, mask):
        return poses, mask

    def decode(self, tokens, memory, mask):
        return self.table[tokens].clone()


@pytest.mark.parametrize("seed", range(5))
def test_wide_beam_finds_the_best_sentence(seed):
    model, V, longest = FixedModel(6, seed), 6, 4
    best = (-float("inf"), None)

    def explore(ids, total):
        nonlocal best
        if ids[-1] == EOS or len(ids) == longest:
            best = max(best, (total / (len(ids) - 1), ids))
            return
        scores = model.table[ids[-1]].clone()
        scores[[PAD, BOS]] = -float("inf")
        for i, s in enumerate(scores.log_softmax(-1).tolist()):
            if i not in (PAD, BOS):
                explore(ids + [i], total + s)
    explore([BOS], 0.0)
    found = beam_search(model, torch.zeros(2, 1), torch.ones(2, 1), longest, beam_size=V ** 3)
    for row in found.tolist():
        assert [i for i in row if i != PAD] == best[1]


def test_beam_of_one_is_greedy():
    config = tiny_config(dropout=0.0)
    torch.manual_seed(0)
    model = SignTranslator(config, 20).eval()
    poses, mask = torch.randn(5, 12, 75, 4), torch.arange(12)[None] < torch.tensor([12, 3, 7, 9, 12])[:, None]
    assert torch.equal(greedy_search(model, poses, mask, 10), beam_search(model, poses, mask, 10, 1))


def test_scores():
    refs = ["he went home today .", "she saw the river now ."]
    perfect = score(refs, refs)
    assert perfect["bleu4"] == pytest.approx(100) and perfect["wer"] == 0
    assert score(["x", "y"], refs)["rougeL"] == 0


def test_paused_training_ends_exactly_like_uninterrupted_training(small_data, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "pick_device", lambda: torch.device("cpu"))
    config = tiny_config(max_epochs=2, use_augmentation=True)
    args = (config, [small_data["poses"]], small_data["meta"])
    assert training.train(*args, tmp_path / "whole") == "finished"

    # Pause after every single batch, moving to a new folder each time like a new Kaggle session.
    previous, sessions = None, 0
    while True:
        run = tmp_path / f"session{sessions}"
        result = training.train(*args, run, resume_from=previous, max_hours=0)
        previous, sessions = run, sessions + 1
        if result == "finished":
            break
    assert sessions > 10
    whole, parts = (torch.load(d / "last.pt") for d in (tmp_path / "whole", previous))
    for name, value in whole["model"].items():
        assert torch.equal(value, parts["model"][name]), name
    assert (tmp_path / "whole/log.jsonl").read_text() == (previous / "log.jsonl").read_text()


def test_changed_settings_or_data_cannot_be_resumed(small_data, tmp_path):
    config = tiny_config(max_epochs=1)
    args = ([small_data["poses"]], small_data["meta"], tmp_path / "run")
    training.train(config, *args)
    with pytest.raises(ValueError, match="dropout"):
        training.train(replace(config, dropout=0.1), *args)
    with pytest.raises(ValueError, match="data changed"):
        training.train(config, *args, limit_clips=20)


def test_a_run_started_before_a_new_setting_existed_can_resume(small_data, tmp_path):
    args = ([small_data["poses"]], small_data["meta"], tmp_path / "run")
    training.train(tiny_config(max_epochs=1), *args)
    saved = torch.load(tmp_path / "run/last.pt")
    del saved["config"]["use_face"]
    torch.save(saved, tmp_path / "run/last.pt")
    assert training.train(tiny_config(max_epochs=2), *args) == "finished"


def test_face_is_joined_to_its_clips_and_trains(small_data, small_face, tmp_path):
    from evaluate import evaluate as score_run
    data = ([small_data["poses"], small_face["folder"]], small_data["meta"])
    clips, tokenizer = (list_clips(*data, "train"), Tokenizer.load(small_data["meta"] / "tokenizer.json"))
    assert all(c.face for c in clips)
    config = tiny_config(use_face=True, use_part_embedding=True, max_epochs=1)
    features, _ = ClipDataset(clips, tokenizer, config)[0]
    assert features.shape[1] == 121
    without, _ = load(small_data)
    with pytest.raises(ValueError, match="Attach the face dataset"):
        ClipDataset(without, tokenizer, config)[0]
    training.train(config, *data, tmp_path / "run")
    report = score_run(tmp_path / "run", *data, tmp_path / "out", swap_poses="same_video")
    assert set(report["all"]) == set(report["real_poses"])


def test_stops_early_and_keeps_the_best(small_data, tmp_path, monkeypatch):
    losses = iter([5.0, 4.0, 4.5, 4.6, 1.0])
    monkeypatch.setattr(training, "validation_loss", lambda *a: next(losses))
    training.train(tiny_config(max_epochs=10, patience=2), [small_data["poses"]], small_data["meta"],
                   tmp_path / "run", limit_clips=16)
    log = [json.loads(line) for line in (tmp_path / "run/log.jsonl").read_text().splitlines()]
    assert len(log) == 4
    assert torch.load(tmp_path / "run/best.pt")["epoch"] == 2


def test_evaluate_and_test_set_guard(small_data, tmp_path):
    data = ([small_data["poses"]], small_data["meta"])
    training.train(tiny_config(max_epochs=1), *data, tmp_path / "run")
    for swap in (False, True):
        report = evaluate(tmp_path / "run", *data, tmp_path / "out", beam_size=2, swap_poses=swap)
        assert set(report["all"]) == {"bleu1", "bleu2", "bleu3", "bleu4", "rougeL", "wer"}
    strict = evaluate(tmp_path / "run", *data, tmp_path / "out", swap_poses="same_video")
    assert set(strict["real_poses"]) == set(strict["all"])
    assert strict["clips"] == len(list_clips(*data, "val"))     # every fake video has 3 sentences
    saved = json.loads((tmp_path / "out/val_beam1_samevideo.json").read_text())
    assert all("model_with_real_poses" in row for row in saved["predictions"])
    with pytest.raises(ValueError, match="swap_poses"):
        evaluate(tmp_path / "run", *data, tmp_path / "out", swap_poses="other")
    evaluate(tmp_path / "run", *data, tmp_path / "out", split="test")
    with pytest.raises(RuntimeError, match="already exists"):
        evaluate(tmp_path / "run", *data, tmp_path / "out", split="test")


def test_memorize_from_real_files(small_data):
    share = training.memorize(tiny_config(d_model=64, d_ff=128), [small_data["poses"]],
                              small_data["meta"], clips=20, steps=600)
    assert share == 1.0

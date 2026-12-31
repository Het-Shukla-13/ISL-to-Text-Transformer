"""Load converted clips in batches."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.convert import read_chunk_info
from data.pose import build_features
from data.prepare import load_split
from data.tokenizer import PAD


@dataclass(frozen=True)
class Clip:
    uid: str
    video: str
    text: str
    seen: bool      # is the same sentence also in the training set?
    chunk: str      # path without the ending
    start: int      # first frame inside the chunk
    frames: int
    face: str | None = None     # path of the matching face chunk without the ending, if attached


def find_folders(root, pattern):
    """Folders under root that contain a file matching pattern."""
    return sorted({p.parent for p in Path(root).rglob(pattern)})


def face_chunks(folders):
    """{chunk name: path without the ending} for every finished face chunk."""
    found = {}
    for folder in folders:
        for p in Path(folder).glob("chunk_*_face_detected.npy"):
            name = p.name.removesuffix("_face_detected.npy")
            if name in found:
                raise ValueError(f"two folders contain the face of {name}; attach each part only once")
            found[name] = str(p.parent / name)
    return found


def list_clips(data_dirs, meta_dir, split):
    """Every converted clip of a split, always in the same order.

    data_dirs may also contain face folders; each clip then knows where its face is.
    """
    wanted = load_split(meta_dir, split)
    faces = face_chunks(data_dirs)
    clips = []
    for path, info in read_chunk_info(data_dirs):
        start = 0
        for uid, frames in zip(info["uids"], info["frames"]):
            if uid in wanted:
                clips.append(Clip(uid=uid, chunk=str(path), start=start, frames=frames,
                                  face=faces.get(path.name), **wanted[uid]))
            start += frames
    if len({c.uid for c in clips}) != len(clips):
        raise ValueError("some clips were converted twice")
    if not clips:
        raise ValueError(f"no converted {split} clips in {[str(d) for d in data_dirs]}")
    return clips


@lru_cache(maxsize=1024)
def _open(path):
    return np.load(path, mmap_mode="r")     # reads only the parts we use, not the whole file


class ClipDataset(Dataset):
    def __init__(self, clips, tokenizer, config, epoch=None, pose_from=None):
        """epoch: turns on augmentation, different in every epoch.
        pose_from: for each clip, the index of the clip whose poses are used."""
        self.clips, self.tokenizer, self.config = clips, tokenizer, config
        self.epoch, self.pose_from = epoch, pose_from

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        clip = self.clips[i if self.pose_from is None else self.pose_from[i]]
        where = slice(clip.start, clip.start + clip.frames)
        rng = None
        if self.epoch is not None and self.config.use_augmentation:
            rng = np.random.default_rng([self.config.seed, self.epoch, i])
        points = np.array(_open(clip.chunk + "_points.npy")[where])
        detected = np.array(_open(clip.chunk + "_detected.npy")[where])
        if self.config.use_face:
            if clip.face is None:
                raise ValueError(f"use_face is on, but there are no face points for {Path(clip.chunk).name}. "
                                 "Attach the face dataset.")
            face = np.array(_open(clip.face + "_face.npy")[where])
            if len(face) != len(points):
                raise ValueError(f"the face of {clip.uid} does not match its clip")
            points = np.concatenate([points, face], axis=1)
            detected = np.concatenate([detected, np.array(_open(clip.face + "_face_detected.npy")[where])[:, None]],
                                      axis=1)
        features = build_features(points, detected, self.config, rng)
        tokens = self.tokenizer.encode(self.clips[i].text, self.config.max_tokens)
        return torch.from_numpy(features), torch.tensor(tokens)


def collate(samples):
    """Pad a batch to its own longest clip and sentence, and say what is real."""
    poses, tokens = zip(*samples)
    lengths = torch.tensor([len(p) for p in poses])
    pose_mask = torch.arange(int(lengths.max()))[None] < lengths[:, None]
    return (torch.nn.utils.rnn.pad_sequence(poses, batch_first=True), pose_mask,
            torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=PAD))


def training_batches(clips, config, epoch):
    """A new shuffle for every epoch, as lists of clip numbers.

    Chunks are shuffled, then a few are mixed at a time. Inside such a group,
    clips of similar length go together so little time is wasted on padding.
    The same epoch always gives the same list, so training can resume inside it.
    """
    rng = np.random.default_rng([config.seed, epoch])
    by_chunk = {}
    for i, clip in enumerate(clips):
        by_chunk.setdefault(clip.chunk, []).append(i)
    chunks = list(by_chunk.values())
    order = rng.permutation(len(chunks))
    batches = []
    for g in range(0, len(chunks), config.chunks_per_group):
        members = np.concatenate([chunks[k] for k in order[g:g + config.chunks_per_group]])
        lengths = np.array([clips[i].frames for i in members]) * rng.uniform(0.9, 1.1, len(members))
        members = members[np.argsort(lengths)]
        group = [members[k:k + config.batch_size].tolist()
                 for k in range(0, len(members), config.batch_size)]
        batches += [group[k] for k in rng.permutation(len(group))]
    return batches


def ordered_batches(clips, batch_size):
    """For validation and testing: every clip once, sorted by length."""
    order = sorted(range(len(clips)), key=lambda i: clips[i].frames)
    return [order[k:k + batch_size] for k in range(0, len(order), batch_size)]


def swapped_poses(clips):
    """Give every clip the poses of a different video with a similar length.

    If scores stay the same with the wrong poses, the model ignores the signing.
    """
    order = sorted(range(len(clips)), key=lambda i: clips[i].frames)
    result = [0] * len(clips)
    for place, i in enumerate(order):
        for step in range(1, len(order)):
            other = order[(place + step) % len(order)]
            if clips[other].video != clips[i].video and clips[other].text != clips[i].text:
                result[i] = other
                break
        else:
            raise ValueError("need clips from at least two videos with different sentences")
    return result


def same_video_poses(clips):
    """Give every clip the poses of another clip from the same video, with a similar length.

    The stricter test: same signer, place and topic, only the signing differs. If the
    scores stay the same, the model only recognises the kind of video, not the signs.
    A clip whose video has no other clip with a different sentence gets None.
    """
    by_video = {}
    for i, clip in enumerate(clips):
        by_video.setdefault(clip.video, []).append(i)
    result = []
    for clip in clips:
        others = [j for j in by_video[clip.video] if clips[j].text != clip.text]
        result.append(min(others, key=lambda j: (abs(clips[j].frames - clip.frames), j)) if others else None)
    return result


def make_loader(dataset, batches, config):
    return DataLoader(dataset, batch_sampler=batches, collate_fn=collate,
                      num_workers=config.num_workers, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator())  # its own, so resuming stays exact

"""Stream the official iSign poses and keep a small version of each clip.

The poses are one 170 GB zip, cut into 4 files on Hugging Face. We never store
it. We read it piece by piece over the internet, as if the 4 files were one,
and save only the 75 body and hand points.
"""
import io
import json
import os
import time
import zipfile
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from data.pose import (FACE, FACE_MESH_SIZE, FACE_POINTS, LEFT_SHOULDER, PARTS, RIGHT_SHOULDER,
                       WITH_FACE, parts_of)

REPO = "Exploration-Lab/iSign"
POSE_FILES = [f"iSign-poses_v1.1_part_a{x}" for x in "abcd"]
CSV_FILE = "iSign_v1.1.csv"

# Names inside the .pose files, in the order of data.pose.PARTS.
COMPONENTS = ["POSE_LANDMARKS", "LEFT_HAND_LANDMARKS", "RIGHT_HAND_LANDMARKS"]
FACE_COMPONENT = "FACE_LANDMARKS"


class DownloadError(Exception):
    """The internet failed. The clip is fine and must not be skipped."""


class RemoteFile(io.RawIOBase):
    """Several files on a server that behave like one local file.

    Downloads large blocks, keeps the last few, and fetches the next one in the
    background, because the converter reads the file from start to end.
    """

    def __init__(self, urls, sizes, headers=None, block_size=32 * 2**20, retries=6):
        self.urls, self.headers = urls, headers or {}
        self.starts = np.cumsum([0, *sizes]).tolist()
        self.size, self.block_size, self.retries = self.starts[-1], block_size, retries
        self.position = 0
        self.blocks = OrderedDict()
        self.pool = ThreadPoolExecutor(2)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise OSError("cannot go before the start of the file")
        self.position = base + offset
        return self.position

    def readinto(self, buffer):
        done, wanted = 0, max(0, min(len(buffer), self.size - self.position))
        while done < wanted:
            number, offset = divmod(self.position, self.block_size)
            piece = self._block(number)[offset:offset + wanted - done]
            buffer[done:done + len(piece)] = piece
            done += len(piece)
            self.position += len(piece)
        return done

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().close()

    def _block(self, number):
        if number not in self.blocks:
            self.blocks[number] = self.pool.submit(self._download_block, number)
        self.blocks.move_to_end(number)
        try:
            data = self.blocks[number].result()
        except Exception:
            del self.blocks[number]
            raise
        # Reading in order? Then the next block is needed soon.
        ahead = number + 1
        if number - 1 in self.blocks and ahead not in self.blocks and ahead * self.block_size < self.size:
            self.blocks[ahead] = self.pool.submit(self._download_block, ahead)
        while len(self.blocks) > 4:
            self.blocks.popitem(last=False)
        return data

    def _download_block(self, number):
        start = number * self.block_size
        end = min(start + self.block_size, self.size)
        pieces = []
        for url, first, last in zip(self.urls, self.starts, self.starts[1:]):
            if start < last and end > first:        # this file holds part of the block
                pieces.append(self._download(url, max(start, first) - first, min(end, last) - first))
        return b"".join(pieces)

    def _download(self, url, start, end):
        headers = {**self.headers, "Range": f"bytes={start}-{end - 1}"}
        for attempt in range(self.retries):
            if attempt:
                time.sleep(min(2 ** attempt, 30))
            try:
                reply = requests.get(url, headers=headers, timeout=60)
            except requests.RequestException as error:
                problem = type(error).__name__
                continue
            if reply.status_code in (401, 403):
                raise DownloadError("Hugging Face refused access. Check that HF_TOKEN is right and "
                                    "that its account accepted the iSign terms.")
            if reply.status_code == 206 and len(reply.content) == end - start:
                return reply.content
            problem = f"status {reply.status_code}, {len(reply.content)} bytes"
        raise DownloadError(f"download kept failing: {problem}")


def open_isign_poses(token):
    """The official pose zip on Hugging Face, opened without downloading it."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    urls = [hf_hub_url(REPO, name, repo_type="dataset") for name in POSE_FILES]
    sizes = [get_hf_file_metadata(url, token=token).size for url in urls]
    return zipfile.ZipFile(RemoteFile(urls, sizes, {"Authorization": f"Bearer {token}"}))


def download_csv(token):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, CSV_FILE, repo_type="dataset", token=token)


def pose_members(archive):
    """{uid: zip entry}, in the order they are stored, so reading never jumps back."""
    entries = [e for e in archive.infolist()
               if e.filename.endswith(".pose") and not e.filename.startswith("__MACOSX")]
    entries.sort(key=lambda e: e.header_offset)
    return {Path(e.filename).name.removesuffix(".pose"): e for e in entries}


def read_pose(data, face=False):
    """.pose file -> points (frames, 75, 3) in pixels, and detected (frames, 3).

    face=True adds the 46 chosen face points after the others, (frames, 121, 3),
    and a fourth "detected" column for the face.
    """
    from pose_format import Pose
    pose = Pose.read(data)
    found = {c.name: c for c in pose.header.components}
    wanted = COMPONENTS + ([FACE_COMPONENT] if face else [])
    missing = [name for name in wanted if name not in found]
    if missing:
        raise ValueError(f"parts missing from the pose file: {missing}")
    body = found["POSE_LANDMARKS"].points
    if (body[LEFT_SHOULDER], body[RIGHT_SHOULDER]) != ("LEFT_SHOULDER", "RIGHT_SHOULDER"):
        raise ValueError("the body points are in an unexpected order")

    # Find each part by name instead of trusting its position in the file.
    first, index = 0, {}
    for component in pose.header.components:
        index[component.name] = np.arange(first, first + len(component.points))
        first += len(component.points)
    keep = np.concatenate([index[name] for name in COMPONENTS])
    if [len(index[name]) for name in COMPONENTS] != [p.stop - p.start for p in PARTS.values()]:
        raise ValueError("a part has an unexpected number of points")
    if face:
        if len(index[FACE_COMPONENT]) != FACE_MESH_SIZE:
            raise ValueError(f"the face has {len(index[FACE_COMPONENT])} points, not {FACE_MESH_SIZE}")
        keep = np.concatenate([keep, index[FACE_COMPONENT][FACE_POINTS]])

    points = np.ma.filled(pose.body.data, 0)[:, 0][:, keep, :3].astype(np.float32)
    confidence = np.ma.filled(pose.body.confidence, 0)[:, 0][:, keep]
    layout = WITH_FACE if face else PARTS
    detected = np.stack([(confidence[:, p] > 0).any(1) for p in layout.values()], axis=1)
    size = pose.header.dimensions
    return to_pixels(points, detected, size.width, size.height), detected


def to_pixels(points, detected, width, height):
    """Put x, y and z on the same scale.

    MediaPipe gives fractions of the image size, with z on the scale of x. The
    files store x and y in pixels but usually leave z as a fraction, which would
    make depth thousands of times too small.
    """
    body = np.abs(points[detected[:, 0], PARTS["body"]])
    if not len(body):
        return points
    if np.median(body[..., 0]) < 3:             # x is still a fraction
        if width <= 1 or height <= 1:
            raise ValueError("the pose file does not say how large the video was")
        points[..., 0] *= width
        points[..., 1] *= height
    if np.percentile(body[..., 2], 95) < 10:    # z is still a fraction
        points[..., 2] *= width
    return points


def shrink(points, detected):
    """Move and scale a clip so it can be stored in half precision.

    Pixel values near 1000 would lose detail. data.pose.normalize gives the same
    result before and after this, because it removes position and size anyway.
    """
    body = detected[:, 0]
    left, right = points[body, LEFT_SHOULDER, :2], points[body, RIGHT_SHOULDER, :2]
    width = np.median(np.linalg.norm(left - right, axis=1))
    if width < 1e-6:
        raise ValueError("shoulders are at the same place")
    points = points.copy()
    points[..., :2] -= np.median((left + right) / 2, axis=0)
    points /= width
    for i, part in enumerate(parts_of(detected).values()):
        points[~detected[:, i], part] = 0
    return points.astype(np.float16)


def why_skip(points, detected, min_frames=8, max_frames=2000, min_hands=0.1):
    """A reason to leave this clip out, or None if it is usable."""
    if not np.isfinite(points).all():
        return "broken numbers"
    if len(points) < min_frames:
        return "too short"
    if len(points) > max_frames:
        return "too long"
    if detected[:, 0].mean() < 0.5:
        return "body mostly missing"
    if detected[:, 1:].any(1).mean() < min_hands:
        return "almost no hands"
    return None


def read_chunk_info(folders):
    """Descriptions of every finished chunk, sorted by name."""
    found = sorted((p for f in folders for p in Path(f).glob("chunk_*.json")), key=lambda p: p.name)
    names = Counter(p.name for p in found)
    if any(n > 1 for n in names.values()):
        raise ValueError("two folders contain the same chunk number; attach each part only once")
    return [(p.with_suffix(""), json.loads(p.read_text())) for p in found]


def convert(archive, sentences, out_dir, previous_dirs=(), max_clips=None, max_hours=11,
            max_gb=18, clips_per_chunk=500):
    """Convert clips until all are done or a limit is reached. Safe to run again.

    sentences:     {uid: text}. Clips without a sentence are ignored.
    previous_dirs: folders from earlier runs, whose clips are not repeated.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    earlier = read_chunk_info([out_dir, *previous_dirs])
    handled = {uid for _, info in earlier for uid in [*info["uids"], *info["skipped"]]}
    number = 1 + max((int(path.name.split("_")[1]) for path, _ in earlier), default=-1)

    members = pose_members(archive)
    todo = [uid for uid in members if uid in sentences and uid not in handled]
    matched = sum(uid in sentences for uid in members)
    print(f"{len(members):,} pose files, {matched:,} with a sentence, "
          f"{len(handled):,} already handled, {len(todo):,} to go")
    if members and matched < len(members) / 2:
        raise ValueError("most pose files have no sentence; the file names are not what we expect")

    started, saved, written, tried = time.time(), 0, 0, 0
    reasons = Counter()
    clips, skipped = [], {}

    def save_chunk():
        nonlocal clips, skipped, number, written
        if not clips and not skipped:
            return
        path = out_dir / f"chunk_{number:05d}"
        if clips:
            np.save(f"{path}_points.npy", np.concatenate([c[1] for c in clips]))
            np.save(f"{path}_detected.npy", np.concatenate([c[2] for c in clips]))
            written += sum(os.path.getsize(f"{path}_{k}.npy") for k in ("points", "detected"))
        info = {"uids": [c[0] for c in clips], "frames": [len(c[1]) for c in clips],
                "skipped": skipped}
        # Written last: a chunk without this file is unfinished and gets redone.
        temporary = Path(f"{path}.tmp")
        temporary.write_text(json.dumps(info))
        os.replace(temporary, f"{path}.json")
        clips, skipped, number = [], {}, number + 1
        minutes = (time.time() - started) / 60
        print(f"{path.name}: {saved:,} clips saved, {written / 1e9:.1f} GB, "
              f"{minutes:.0f} min, {saved / max(minutes, 1e-9):.0f} clips/min", flush=True)

    stopped = None
    for uid in todo:
        if max_clips is not None and saved >= max_clips:
            stopped = "clip limit"
        elif time.time() - started > max_hours * 3600:
            stopped = "time limit"
        elif written > max_gb * 1e9:
            stopped = "size limit"
        if stopped:
            break
        tried += 1
        try:
            points, detected = read_pose(archive.read(members[uid]))
            reason = why_skip(points, detected)
            if reason is None:
                points = shrink(points, detected)
        except (DownloadError, MemoryError):
            save_chunk()        # keep what we have, then report the real problem
            raise
        except Exception as error:
            reason = f"unreadable: {error}"
        if reason is None:
            clips.append((uid, points, detected))
            saved += 1
        else:
            skipped[uid] = reason
            reasons[reason] += 1
            if tried <= 100 and sum(reasons.values()) > 50:
                raise ValueError(f"more than half of the first clips are unusable: {dict(reasons)}")
        if len(clips) >= clips_per_chunk:
            save_chunk()
    save_chunk()
    print(f"Saved {saved:,} clips. Skipped: {dict(reasons) or 'none'}. "
          + (f"Stopped at the {stopped}, run again to continue." if stopped else "All clips are done."))
    return {"saved": saved, "skipped": dict(reasons), "finished": stopped is None}


def face_chunks_done(folders):
    """Names of chunks whose face points are finished."""
    return {p.name.removesuffix("_face_detected.npy")
            for f in folders for p in Path(f).glob("chunk_*_face_detected.npy")}


def extract_face(archive, chunk_dirs, out_dir, previous_dirs=(), max_hours=11, max_gb=18):
    """Add the face to clips that were converted without it. Safe to run again.

    For every chunk in chunk_dirs it writes chunk_XXXXX_face.npy (frames, 46, 3)
    and chunk_XXXXX_face_detected.npy (frames,), frame for frame in the same order
    as the chunk, so the two folders can be used together. The face is moved and
    scaled exactly like the body was, so the two fit together.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = [(path, info) for path, info in read_chunk_info(chunk_dirs) if info["uids"]]
    if not chunks:
        raise ValueError(f"no converted chunks in {[str(d) for d in chunk_dirs]}")
    done = face_chunks_done([out_dir, *previous_dirs])
    todo = [(path, info) for path, info in chunks if path.name not in done]
    members = pose_members(archive)
    absent = [uid for _, info in todo for uid in info["uids"] if uid not in members]
    if absent:
        raise ValueError(f"{len(absent)} converted clips are not in the pose files, e.g. {absent[:3]}")
    print(f"{len(chunks)} chunks, {len(chunks) - len(todo)} already have a face, {len(todo)} to go", flush=True)

    started, written, clips, finished, stopped = time.time(), 0, 0, 0, None
    for path, info in todo:
        if time.time() - started >= max_hours * 3600:
            stopped = "time limit"
        elif written > max_gb * 1e9:
            stopped = "size limit"
        if stopped:
            break
        faces, flags = [], []
        for uid, frames in zip(info["uids"], info["frames"]):
            points, detected = read_pose(archive.read(members[uid]), face=True)
            if len(points) != frames:
                raise ValueError(f"{uid} has {len(points)} frames, but {frames} were converted")
            points = shrink(points, detected)
            faces.append(points[:, FACE])
            flags.append(detected[:, -1])
        target = out_dir / path.name
        np.save(f"{target}_face.npy", np.concatenate(faces))
        # Written last, under another name first: a chunk without it is unfinished and gets redone.
        np.save(f"{target}_face_detected.tmp.npy", np.concatenate(flags))
        os.replace(f"{target}_face_detected.tmp.npy", f"{target}_face_detected.npy")
        written += sum(os.path.getsize(f"{target}_{k}.npy") for k in ("face", "face_detected"))
        clips += len(info["uids"])
        finished += 1
        minutes = (time.time() - started) / 60
        print(f"{path.name}: {finished} of {len(todo)} chunks, {written / 1e9:.1f} GB, {minutes:.0f} min, "
              f"{clips / max(minutes, 1e-9):.0f} clips/min", flush=True)
    print(f"Added the face to {clips:,} clips. "
          + (f"Stopped at the {stopped}, run again to continue." if stopped else "All chunks are done."))
    return {"chunks": finished, "clips": clips, "finished": stopped is None}


def inspect(archive, clips=20):
    """Look at a few real files before converting everything."""
    from pose_format import Pose
    members = pose_members(archive)
    chosen = list(members)[:clips]
    pose = Pose.read(archive.read(members[chosen[0]]))
    size = pose.header.dimensions
    print("Parts:", {c.name: len(c.points) for c in pose.header.components})
    print(f"Video size {size.width} x {size.height}, {pose.body.fps} frames per second")
    raw = np.ma.filled(pose.body.data, 0)[:, 0, :33]
    print("Raw body range:", {a: (round(float(raw[..., i].min()), 2), round(float(raw[..., i].max()), 2))
                              for i, a in enumerate("xyz")})
    for uid in chosen:
        points, detected = read_pose(archive.read(members[uid]))
        body, left, right = (detected.mean(0) * 100).round()
        print(f"{uid:22} {len(points):4} frames  body {body:3.0f}%  left hand {left:3.0f}%  "
              f"right hand {right:3.0f}%  {why_skip(points, detected) or 'ok'}")
    return read_pose(archive.read(members[chosen[0]]))

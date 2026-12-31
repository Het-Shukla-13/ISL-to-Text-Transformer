"""Made-up clips and pose files, so tests need no real data."""
import csv
import io
import zipfile

import numpy as np


def fake_clip(frames, seed=0, face=False):
    """75 points (121 with the face) and which parts were detected."""
    count, parts = (121, 4) if face else (75, 3)
    rng = np.random.default_rng(seed)
    start = rng.normal(size=(1, count, 3))
    points = start + rng.normal(scale=0.05, size=(frames, count, 3)).cumsum(axis=0)
    points[:, 11, :2] = [1.0, 0.0]      # shoulders
    points[:, 12, :2] = [-1.0, 0.0]
    return points.astype(np.float32), np.ones((frames, parts), dtype=bool)


def pose_file(points, detected, width=640, height=480, swap_order=False, face=None, face_detected=None):
    """A real .pose file as MediaPipe Holistic would give, face included.

    points are in pixels; z is stored as a fraction of the width, like the real library.
    face: (frames, 468, 3) in pixels, the whole face mesh; filler if not given.
    """
    from pose_format import Pose
    from pose_format.numpy import NumPyPoseBody
    from pose_format.pose_header import PoseHeader, PoseHeaderComponent, PoseHeaderDimensions
    body_names = [f"BODY_{i}" for i in range(33)]
    body_names[11:13] = ["LEFT_SHOULDER", "RIGHT_SHOULDER"]
    hand_names = [f"HAND_{i}" for i in range(21)]
    frames = len(points)
    points = points.copy()
    points[..., 2] /= width
    confidence = np.concatenate([np.repeat(detected[:, i:i + 1], n, axis=1)
                                 for i, n in enumerate((33, 21, 21))], axis=1).astype(np.float32)
    if face is None:
        face = np.full((frames, 468, 3), 7.0)
    else:
        face = face.copy()
        face[..., 2] /= width
    if face_detected is None:
        face_detected = np.ones(frames, dtype=bool)
    face_confidence = np.repeat(face_detected[:, None], 468, axis=1).astype(np.float32)
    parts = [("POSE_LANDMARKS", body_names, points[:, :33], confidence[:, :33]),
             ("FACE_LANDMARKS", [str(i) for i in range(468)], face, face_confidence),
             ("LEFT_HAND_LANDMARKS", hand_names, points[:, 33:54], confidence[:, 33:54]),
             ("RIGHT_HAND_LANDMARKS", hand_names, points[:, 54:], confidence[:, 54:])]
    if swap_order:
        parts = parts[::-1]
    header = PoseHeader(0.1, PoseHeaderDimensions(width, height, 0),
                        [PoseHeaderComponent(n, names, [(0, 1)], [(255, 0, 0)], "XYZC")
                         for n, names, _, _ in parts])
    data = np.concatenate([p[2] for p in parts], axis=1)[:, None].astype(np.float32)
    conf = np.concatenate([p[3] for p in parts], axis=1)[:, None].astype(np.float32)
    buffer = io.BytesIO()
    Pose(header, NumPyPoseBody(25, data, conf)).write(buffer)
    return buffer.getvalue()


def fake_isign(folder, videos=40, clips_per_video=3):
    """A small poses.zip and iSign CSV. Returns their paths."""
    words = "he she we they went came saw home school river today now happy sad".split()
    rng = np.random.default_rng(0)
    rows = []
    with zipfile.ZipFile(folder / "poses.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for v in range(videos):
            for c in range(1, clips_per_video + 1):
                uid = f"video{v:03d}-{c}"
                points, detected = fake_clip(int(rng.integers(12, 40)), seed=v * 10 + c)
                points = points * 60 + [300, 200, 0]
                archive.writestr(f"poses/{uid}.pose", pose_file(points, detected))
                rows.append((uid, " ".join(rng.choice(words, 4)).capitalize() + "."))
        archive.writestr("poses/broken-1.pose", b"this is not a pose file")
        points, detected = fake_clip(20)
        detected[:, 1:] = False
        archive.writestr("poses/nohands-1.pose", pose_file(points * 60 + 300, detected))
        archive.writestr("poses/nolabel-1.pose", pose_file(points * 60 + 300, detected))
    rows += [("broken-1", "Broken."), ("nohands-1", "No hands."), ("nolabel-1", " ")]
    with open(folder / "isign.csv", "w", newline="") as f:
        csv.writer(f).writerows([("uid", "text"), *rows])
    return folder / "poses.zip", folder / "isign.csv"

"""Turn raw body, hand and face points into the numbers the model reads.

A clip is an array of shape (frames, 75, 3): 75 points, each with x, y, z.
`detected` has shape (frames, 3) and says whether the body, left hand and
right hand were found in each frame. With the face, it is (frames, 121, 3)
and (frames, 4): the 46 face points come after the others.
"""
import numpy as np

# Order of the 75 points (MediaPipe Holistic without the face mesh).
PARTS = {"body": slice(0, 33), "left_hand": slice(33, 54), "right_hand": slice(54, 75)}
NUM_POINTS = 75
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12

# The face points we keep, out of MediaPipe's 468-point face mesh. The numbers are
# positions in that mesh. Eyebrows, eyes and lips carry questions, negation and
# mouthed words; nose, chin and cheeks show where the head points.
FACE_GROUPS = {
    "right_eyebrow": [70, 63, 105, 66, 107],
    "left_eyebrow": [300, 293, 334, 296, 336],
    "right_eye": [33, 160, 158, 133, 153, 144],
    "left_eye": [362, 385, 387, 263, 373, 380],
    "outer_lips": [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91],
    "inner_lips": [78, 81, 13, 311, 308, 402, 14, 178],
    "nose_and_chin": [1, 152],
    "cheeks": [234, 454],
}
FACE_POINTS = [i for group in FACE_GROUPS.values() for i in group]
FACE_MESH_SIZE = 468
FACE = slice(NUM_POINTS, NUM_POINTS + len(FACE_POINTS))
WITH_FACE = {**PARTS, "face": FACE}


def parts(config):
    """The parts the model reads, and where each one is."""
    return WITH_FACE if config.use_face else PARTS


def num_points(config):
    return FACE.stop if config.use_face else NUM_POINTS


def parts_of(detected):
    """The parts of a clip, told by how many "detected" columns it has."""
    return WITH_FACE if detected.shape[1] == len(WITH_FACE) else PARTS


def limit_frames(points, detected, max_frames):
    """Thin out a long clip evenly, so its ending is kept instead of cut off."""
    if len(points) <= max_frames:
        return points, detected
    keep = np.linspace(0, len(points) - 1, max_frames).round().astype(int)
    return points[keep], detected[keep]


def normalize(points, detected):
    """Make the signer's position and size in the video irrelevant.

    x and y are measured from the middle of the shoulders, and everything is
    divided by the shoulder width. Parts that were not detected become zeros.
    z is only scaled, because MediaPipe measures it from a different origin for
    the body and for each hand.
    """
    points = np.nan_to_num(points.astype(np.float32))
    detected = detected.astype(bool)
    has_body = detected[:, 0]
    if not has_body.any():
        raise ValueError("no body detected in this clip")

    left, right = points[:, LEFT_SHOULDER, :2], points[:, RIGHT_SHOULDER, :2]
    center = (left + right) / 2
    # Frames without a body borrow the clip's typical center.
    center[~has_body] = np.median(center[has_body], axis=0)
    # One width for the whole clip: turning sideways must not enlarge the signer.
    width = np.median(np.linalg.norm(left - right, axis=1)[has_body])
    if width < 1e-6:
        raise ValueError("shoulders are at the same place")

    points[:, :, :2] -= center[:, None, :]
    points /= width
    return _zero_missing(points, detected)


def velocity(points, detected):
    """How far each point moved since the previous frame.

    Zero when a part is missing in either frame, otherwise a hand appearing
    would look like a huge jump.
    """
    moved = np.zeros_like(points)
    moved[1:] = points[1:] - points[:-1]
    in_both = np.zeros_like(detected, dtype=bool)
    in_both[1:] = detected[1:].astype(bool) & detected[:-1].astype(bool)
    return _zero_missing(moved, in_both)


def change_timing(points, detected, rng):
    """Augmentation: sign up to 25% faster or slower, and lose a few frames."""
    frames = max(2, round(len(points) / rng.uniform(0.8, 1.25)))
    keep = np.linspace(0, len(points) - 1, frames).round().astype(int)
    kept = rng.random(frames) >= rng.uniform(0, 0.1)
    if kept.sum() >= 2:
        keep = keep[kept]
    return points[keep], detected[keep]


def change_shape(points, detected, rng):
    """Augmentation: tilt, stretch and shift the signer slightly.

    Must come after normalize, which would undo it.
    """
    angle = rng.normal(0, np.radians(5))
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = points.copy()
    points[..., :2] = points[..., :2] @ turn.T * rng.uniform(0.9, 1.1, 2) + rng.normal(0, 0.05, 2)
    return _zero_missing(points.astype(np.float32), detected.astype(bool))


def build_features(points, detected, config, rng=None):
    """Raw clip -> (frames, points, channels): 75 points, or 121 with the face.

    Channels are x, y, z, a "was this part detected" flag, and optionally the
    movement in x, y, z. Passing a random generator turns on augmentation.
    """
    layout = parts(config)
    if points.shape[1:] != (num_points(config), 3) or detected.shape != (len(points), len(layout)):
        raise ValueError(f"unexpected shapes {points.shape} and {detected.shape}"
                         + (" (use_face is on: are the face points attached?)" if config.use_face else ""))
    if rng is not None:
        points, detected = change_timing(points, detected, rng)
    points, detected = limit_frames(points, detected, config.max_frames)
    points = normalize(points, detected)
    if rng is not None:
        points = change_shape(points, detected, rng)

    flags = np.zeros((len(points), num_points(config), 1), dtype=np.float32)
    for i, part in enumerate(layout.values()):
        flags[:, part, 0] = detected[:, i, None]
    channels = [points, flags]
    if config.use_velocity:
        channels.append(velocity(points, detected))
    return np.concatenate(channels, axis=-1)


def num_channels(config):
    return 7 if config.use_velocity else 4


def _zero_missing(values, detected):
    for i, part in enumerate(parts_of(detected).values()):
        values[~detected[:, i], part] = 0
    return values

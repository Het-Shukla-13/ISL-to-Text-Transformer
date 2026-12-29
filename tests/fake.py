"""Made-up clips, so tests need no real data."""
import numpy as np


def fake_clip(frames, seed=0):
    rng = np.random.default_rng(seed)
    start = rng.normal(size=(1, 75, 3))
    points = start + rng.normal(scale=0.05, size=(frames, 75, 3)).cumsum(axis=0)
    points[:, 11, :2] = [1.0, 0.0]      # shoulders
    points[:, 12, :2] = [-1.0, 0.0]
    return points.astype(np.float32), np.ones((frames, 3), dtype=bool)

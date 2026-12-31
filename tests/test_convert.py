import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from data.convert import (DownloadError, RemoteFile, convert, read_chunk_info, read_pose, shrink,
                          to_pixels)
from data.pose import normalize
from data.prepare import load_split, read_sentences
from fake import fake_clip, pose_file


@pytest.fixture
def server():
    """A web server that can send parts of files, like Hugging Face."""
    files, failures = {}, []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Authorization") != "Bearer secret":
                self.send_response(401); self.end_headers(); return
            if failures:
                self.send_response(failures.pop()); self.end_headers(); return
            start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            body = files[self.path][start:end + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", files, failures
    httpd.shutdown()


def remote(server, data, parts=4, token="secret", **kwargs):
    address, files, _ = server
    cuts = np.linspace(0, len(data), parts + 1).astype(int)
    pieces = [data[a:b] for a, b in zip(cuts, cuts[1:])]
    files.update({f"/{i}": piece for i, piece in enumerate(pieces)})
    return RemoteFile([f"{address}/{i}" for i in range(parts)], [len(p) for p in pieces],
                      {"Authorization": f"Bearer {token}"}, **kwargs)


def test_split_remote_zip_reads_like_a_local_one(server, small_data):
    data = small_data["zip"].read_bytes()
    server[2].append(503)       # one hiccup must not matter
    with zipfile.ZipFile(remote(server, data, block_size=5000)) as far, \
            zipfile.ZipFile(small_data["zip"]) as near:
        assert far.namelist() == near.namelist()
        for name in near.namelist()[:15] + near.namelist()[-3:]:
            assert far.read(name) == near.read(name)


def test_wrong_token_gives_a_clear_error(server):
    with pytest.raises(DownloadError, match="HF_TOKEN"):
        remote(server, b"x" * 100, token="wrong").read(10)


def test_internet_failure_is_not_recorded_as_a_bad_clip(server, small_data, tmp_path):
    data = small_data["zip"].read_bytes()
    file = remote(server, data, block_size=5000, retries=1)
    archive = zipfile.ZipFile(file)
    file.blocks.clear()
    original, calls = file._download, []

    def fails_later(*args):
        calls.append(1)
        if len(calls) > 60:
            raise DownloadError("gone")
        return original(*args)
    file._download = fails_later
    sentences = read_sentences(small_data["csv"])
    with pytest.raises(DownloadError):
        convert(archive, sentences, tmp_path / "a", clips_per_chunk=4)
    done = read_chunk_info([tmp_path / "a"])
    assert done and not any(info["skipped"] for _, info in done)
    # A second run finishes the job without repeating anything.
    with zipfile.ZipFile(small_data["zip"]) as z:
        convert(z, sentences, tmp_path / "b", previous_dirs=[tmp_path / "a"])
    uids = [u for _, info in read_chunk_info([tmp_path / "a", tmp_path / "b"]) for u in info["uids"]]
    assert len(uids) == len(set(uids)) == 120


@pytest.mark.parametrize("swap_order", [False, True])
def test_read_pose_finds_parts_by_name_and_restores_depth(swap_order):
    points, detected = fake_clip(12)
    points = points * 60 + np.array([300, 200, 0], dtype=np.float32)
    detected[3:5, 1] = False
    read, found = read_pose(pose_file(points, detected, swap_order=swap_order))
    np.testing.assert_array_equal(found, detected)
    np.testing.assert_allclose(normalize(read, found), normalize(points, detected), atol=1e-3)


def test_all_ways_of_storing_coordinates_agree():
    points, detected = fake_clip(12)
    pixels = points * 60 + np.array([300, 200, 0], dtype=np.float32)
    mixed = pixels / np.array([1, 1, 640], dtype=np.float32)
    fractions = pixels / np.array([640, 480, 640], dtype=np.float32)
    for stored in (pixels, mixed, fractions):
        np.testing.assert_allclose(to_pixels(stored.copy(), detected, 640, 480), pixels, rtol=1e-4)


def test_shrinking_does_not_change_what_the_model_sees():
    points, detected = fake_clip(30)
    points = points * 100 + np.array([900, 500, 0], dtype=np.float32)
    detected[5:9, 2] = False
    np.testing.assert_allclose(normalize(shrink(points, detected), detected),
                               normalize(points, detected), atol=5e-3)


def test_bad_clips_are_skipped_with_a_reason(small_data):
    skipped = {u: r for _, info in read_chunk_info([small_data["poses"]])
               for u, r in info["skipped"].items()}
    assert set(skipped) == {"broken-1", "nohands-1"}
    assert skipped["nohands-1"] == "almost no hands"
    assert small_data["result"]["saved"] == 120 and small_data["result"]["finished"]


def test_limits_stop_and_a_new_run_continues(small_data, tmp_path):
    sentences = read_sentences(small_data["csv"])
    with zipfile.ZipFile(small_data["zip"]) as z:
        first = convert(z, sentences, tmp_path / "1", max_clips=50, clips_per_chunk=16)
        assert first["saved"] == 50 and not first["finished"]
        assert convert(z, sentences, tmp_path / "t", max_hours=0)["saved"] == 0
        second = convert(z, sentences, tmp_path / "2", previous_dirs=[tmp_path / "1"])
    assert second["saved"] == 70 and second["finished"]
    with pytest.raises(ValueError, match="same chunk"):
        read_chunk_info([tmp_path / "1", tmp_path / "1"])


def test_a_video_is_never_in_two_splits(small_data):
    videos = [{r["video"] for r in load_split(small_data["meta"], s).values()}
              for s in ("train", "val", "test")]
    assert all(videos)
    assert not (videos[0] & videos[1] or videos[0] & videos[2] or videos[1] & videos[2])
    train = {r["text"] for r in load_split(small_data["meta"], "train").values()}
    for r in load_split(small_data["meta"], "test").values():
        assert r["seen"] == (r["text"] in train)


def test_read_pose_with_face_keeps_the_chosen_mesh_points():
    from data.pose import FACE, FACE_POINTS
    points, detected = fake_clip(12)
    points = points * 60 + np.array([300, 200, 0], dtype=np.float32)
    rng = np.random.default_rng(3)
    mesh = (rng.uniform(100, 500, size=(12, 468, 3))).astype(np.float32)
    face_detected = np.ones(12, dtype=bool)
    face_detected[2:4] = False
    data = pose_file(points, detected, face=mesh, face_detected=face_detected)
    read, found = read_pose(data, face=True)
    assert read.shape == (12, 121, 3) and found.shape == (12, 4)
    np.testing.assert_array_equal(found[:, 3], face_detected)
    np.testing.assert_allclose(read[face_detected][:, FACE], mesh[face_detected][:, FACE_POINTS], rtol=1e-4)
    body, body_found = read_pose(data)
    np.testing.assert_array_equal(read[:, :75], body)
    np.testing.assert_array_equal(found[:, :3], body_found)


def test_shrinking_keeps_face_and_body_together():
    points, detected = fake_clip(30, face=True)
    points = points * 100 + np.array([900, 500, 0], dtype=np.float32)
    detected[5:9, 3] = False
    shrunk = shrink(points, detected)
    assert (shrunk[5:9, 75:] == 0).all()
    np.testing.assert_allclose(normalize(shrunk, detected), normalize(points, detected), atol=5e-3)


def test_face_lines_up_with_every_converted_clip(small_data, small_face):
    from data.convert import extract_face, shrink as shrink_clip
    from data.pose import FACE
    assert small_face["result"]["finished"] and small_face["result"]["clips"] == 120
    chunks = read_chunk_info([small_data["poses"]])
    for path, info in chunks:
        face = np.load(small_face["folder"] / f"{path.name}_face.npy")
        flags = np.load(small_face["folder"] / f"{path.name}_face_detected.npy")
        assert face.shape == (sum(info["frames"]), 46, 3) and flags.shape == (sum(info["frames"]),)
    # The first clip's face is exactly what reading it directly gives.
    path, info = chunks[0]
    with zipfile.ZipFile(small_data["zip"]) as z:
        points, detected = read_pose(z.read(f"poses/{info['uids'][0]}.pose"), face=True)
        face = np.load(small_face["folder"] / f"{path.name}_face.npy")[:info["frames"][0]]
        np.testing.assert_array_equal(face, shrink_clip(points, detected)[:, FACE])
        # Nothing is repeated, and the limits stop it cleanly.
        assert extract_face(z, [small_data["poses"]], small_face["folder"])["chunks"] == 0
        assert extract_face(z, [small_data["poses"]], tmp_dir := small_face["folder"].parent / "again",
                            previous_dirs=[small_face["folder"]])["chunks"] == 0
        stopped = extract_face(z, [small_data["poses"]], tmp_dir / "t", max_hours=0)
    assert stopped == {"chunks": 0, "clips": 0, "finished": False}

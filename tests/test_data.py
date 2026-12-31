import numpy as np
import pytest

from config import Config
from data.pose import PARTS, build_features, normalize, num_channels, velocity
from data.tokenizer import BOS, EOS, PAD, Tokenizer
from fake import fake_clip

SENTENCES = ["Make it shorter.", "It must be shorter, he said.", "He was already dead.",
             "This is very sad.", "Don’t make it sad!"] * 5


def test_position_and_size_in_the_video_do_not_matter():
    points, detected = fake_clip(20)
    moved = points * 3
    moved[:, :, :2] += [50, -20]
    np.testing.assert_allclose(
        normalize(points, detected), normalize(moved, detected), atol=1e-4)


def test_missing_hand_is_zero_and_makes_no_jump():
    points, detected = fake_clip(10)
    detected[4:6, 1] = False
    points[4:6, PARTS["left_hand"]] = np.nan
    clean = normalize(points, detected)
    assert np.isfinite(clean).all()
    assert (clean[4:6, PARTS["left_hand"]] == 0).all()
    moved = velocity(clean, detected)
    assert (moved[4:7, PARTS["left_hand"]] == 0).all()
    assert (moved[7, PARTS["left_hand"]] != 0).any()


def test_input_is_not_modified():
    points, detected = fake_clip(10)
    before = points.copy()
    build_features(points, detected, Config(use_velocity=True))
    np.testing.assert_array_equal(points, before)


def test_clip_without_a_body_is_rejected():
    points, detected = fake_clip(5)
    detected[:, 0] = False
    with pytest.raises(ValueError):
        normalize(points, detected)


@pytest.mark.parametrize("use_velocity", [False, True])
def test_feature_shape_and_long_clips(use_velocity):
    config = Config(max_frames=50, use_velocity=use_velocity)
    features = build_features(*fake_clip(120), config)
    assert features.shape == (50, 75, num_channels(config))


def test_tokenizer_round_trip(tmp_path):
    tokenizer = Tokenizer.train(SENTENCES, 200)
    tokenizer.save(tmp_path / "tokenizer.json")
    tokenizer = Tokenizer.load(tmp_path / "tokenizer.json")
    for sentence in SENTENCES:
        ids = tokenizer.encode(sentence)
        assert ids[0] == BOS and ids[-1] == EOS
        assert tokenizer.decode(ids) == sentence.lower().replace("’", "'")


def test_tokenizer_stops_at_eos_and_limits_length():
    tokenizer = Tokenizer.train(SENTENCES, 200)
    ids = tokenizer.encode("make it shorter.")
    assert tokenizer.decode(ids + [PAD] + ids) == "make it shorter."
    short = tokenizer.encode("he was already dead. " * 20, max_tokens=10)
    assert len(short) == 10 and short[-1] == EOS


def test_word_is_the_same_piece_with_and_without_punctuation():
    tokenizer = Tokenizer.train(SENTENCES, 200)
    assert tokenizer.encode("sad")[1:-1] == tokenizer.encode("sad.")[1:-2]


def test_config_round_trip(tmp_path):
    config = Config(d_model=128, use_velocity=True)
    config.save(tmp_path / "config.json")
    assert Config.load(tmp_path / "config.json") == config


def test_face_features_and_missing_face():
    from data.pose import FACE
    config = Config(max_frames=50, use_face=True)
    points, detected = fake_clip(30, face=True)
    detected[3:6, 3] = False
    features = build_features(points, detected, config)
    assert features.shape == (30, 121, num_channels(config))
    assert (features[3:6, FACE] == 0).all()
    assert (features[6, FACE, 3] == 1).all()
    with pytest.raises(ValueError, match="face"):
        build_features(*fake_clip(30), config)

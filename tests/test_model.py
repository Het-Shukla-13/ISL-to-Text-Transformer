import itertools

import pytest
import torch
import torch.nn.functional as F

from config import Config
from data.pose import build_features, num_channels, num_points
from data.tokenizer import BOS, EOS
from fake import fake_clip
from model import MultiHeadAttention, SignTranslator

SWITCHES = [dict(zip(("use_velocity", "use_part_embedding", "use_conv_downsample"), s))
            for s in itertools.product([False, True], repeat=3)]


def small_config(**kwargs):
    settings = dict(d_model=32, num_heads=4, d_ff=64, encoder_layers=2, decoder_layers=2,
                    max_frames=64, max_tokens=16, dropout=0.0)
    return Config(**(settings | kwargs))


def test_attention_matches_pytorch():
    torch.manual_seed(0)
    attention = MultiHeadAttention(32, 4, 0.0)
    x, memory = torch.randn(2, 5, 32), torch.randn(2, 7, 32)
    mask = torch.arange(7)[None, None, None] < torch.tensor([7, 4])[:, None, None, None]
    q, k, v = (attention.split_heads(layer(source)) for layer, source in (
        (attention.to_query, x), (attention.to_key, memory), (attention.to_value, memory)))
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    expected = attention.to_output(expected.transpose(1, 2).reshape(2, 5, 32))
    output, weights = attention(x, memory, mask, return_weights=True)
    torch.testing.assert_close(output, expected)
    assert (weights[1, :, :, 4:] == 0).all()


@pytest.mark.parametrize("switches", SWITCHES + [dict(use_face=True), dict(use_face=True, use_part_embedding=True)])
@pytest.mark.parametrize("frames", [1, 9, 10, 11, 12])
def test_padding_changes_nothing(switches, frames):
    """The bug in the old model: blank frames affected the translation."""
    config = small_config(**switches)
    torch.manual_seed(0)
    model = SignTranslator(config, 50).eval()
    clip = torch.randn(1, frames, num_points(config), num_channels(config))
    tokens = torch.tensor([[BOS, 7, 8, 9]])
    alone = model(clip, torch.ones(1, frames, dtype=torch.bool), tokens)

    # Fill the padding with junk: it must be ignored whatever it contains.
    padded = torch.cat([clip, torch.full((1, 13, num_points(config), num_channels(config)), 99.0)], dim=1)
    mask = torch.arange(frames + 13)[None] < frames
    torch.testing.assert_close(model(padded, mask, tokens), alone, atol=1e-5, rtol=1e-4)


def test_decoder_cannot_see_the_answer_ahead():
    config = small_config()
    torch.manual_seed(0)
    model = SignTranslator(config, 50).eval()
    clip, mask = torch.randn(1, 10, 75, 4), torch.ones(1, 10, dtype=torch.bool)
    a = model(clip, mask, torch.tensor([[BOS, 7, 8, 9]]))
    b = model(clip, mask, torch.tensor([[BOS, 7, 30, 31]]))
    torch.testing.assert_close(a[:, :2], b[:, :2])
    assert not torch.allclose(a[:, 2:], b[:, 2:])


@pytest.mark.parametrize("switches", [SWITCHES[0], SWITCHES[-1], SWITCHES[-1] | dict(use_face=True)])
def test_can_memorize_and_uses_the_poses(switches):
    """Every sentence starts the same way, so only the poses tell them apart."""
    config = small_config(**switches)
    torch.manual_seed(0)
    model = SignTranslator(config, 50)
    poses = torch.stack([torch.from_numpy(build_features(*fake_clip(20, seed, face=config.use_face), config))
                         for seed in range(8)])
    mask = torch.ones(8, 20, dtype=torch.bool)
    words = torch.randint(4, 50, (8, 6))
    tokens = torch.cat([torch.full((8, 1), BOS), words, torch.full((8, 1), EOS)], dim=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for _ in range(200):
        scores = model(poses, mask, tokens[:, :-1])
        loss = F.cross_entropy(scores.flatten(0, 1), tokens[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    # Write the sentences with no answers shown.
    model.eval()
    with torch.no_grad():
        written = torch.full((8, 1), BOS)
        for _ in range(7):
            written = torch.cat([written, model(poses, mask, written)[:, -1:].argmax(-1)], 1)
    assert (written == tokens).all()


def test_baseline_size_is_unchanged_and_the_face_adds_to_it():
    config = Config()
    assert sum(p.numel() for p in SignTranslator(config, 8000).parameters()) == 9_498_880
    with_face = SignTranslator(Config(use_face=True), 8000)
    assert sum(p.numel() for p in with_face.parameters()) == 9_498_880 + 46 * 4 * 256

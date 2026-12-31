import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def tiny_config(**changes):
    from config import Config
    settings = dict(d_model=32, d_ff=64, encoder_layers=1, decoder_layers=1, max_frames=64,
                    max_tokens=24, vocab_size=80, batch_size=8, warmup_steps=20, learning_rate=3e-3,
                    chunks_per_group=2, bleu_clips=6, num_workers=0, max_epochs=3)
    return Config(**(settings | changes))


@pytest.fixture(scope="session")
def small_data(tmp_path_factory):
    """The whole data pipeline, run once on fake iSign data."""
    from data.convert import convert
    from data.prepare import prepare, read_sentences
    from fake import fake_isign
    folder = tmp_path_factory.mktemp("isign")
    archive, csv_path = fake_isign(folder)
    summary = prepare(csv_path, folder / "meta", tiny_config())
    with zipfile.ZipFile(archive) as z:
        result = convert(z, read_sentences(csv_path), folder / "poses", clips_per_chunk=16)
    return {"zip": archive, "csv": csv_path, "meta": folder / "meta", "poses": folder / "poses",
            "summary": summary, "result": result}


@pytest.fixture(scope="session")
def small_face(small_data, tmp_path_factory):
    """The face points of the fake data, made once."""
    from data.convert import extract_face
    folder = tmp_path_factory.mktemp("face")
    with zipfile.ZipFile(small_data["zip"]) as z:
        result = extract_face(z, [small_data["poses"]], folder)
    return {"folder": folder, "result": result}

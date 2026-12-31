"""Every setting for a run, in one place."""
import json
from dataclasses import asdict, dataclass


@dataclass
class Config:
    # Data
    max_frames: int = 512       # longer clips are thinned out evenly to this length
    max_tokens: int = 128       # longest sentence, including <bos> and <eos>
    vocab_size: int = 8000      # number of word pieces

    # Model
    d_model: int = 256          # size of the vector describing each frame or word piece
    num_heads: int = 4
    encoder_layers: int = 4
    decoder_layers: int = 4
    d_ff: int = 1024            # hidden size inside each feed-forward block
    dropout: float = 0.3

    # Improvements. All off = the plain baseline. Turn on one at a time.
    use_velocity: bool = False          # add how far each point moved since the last frame
    use_part_embedding: bool = False    # separate small networks for body and each hand
    use_conv_downsample: bool = False   # make the sequence 4x shorter before the encoder
    use_augmentation: bool = False      # slightly change speed, tilt, size and position
    use_face: bool = False              # add 46 face points (needs the face dataset attached)

    # Training
    batch_size: int = 32
    max_epochs: int = 100
    learning_rate: float = 3e-4         # the highest value, reached after the warmup
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    label_smoothing: float = 0.1        # do not demand 100% certainty, against memorizing
    grad_clip: float = 1.0
    patience: int = 8                   # stop after this many epochs without improvement
    bleu_clips: int = 500               # validation clips translated after each epoch
    chunks_per_group: int = 8           # how many chunks are mixed together when shuffling
    num_workers: int = 2

    # Reproducibility
    seed: int = 42

    def __post_init__(self):
        if self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if self.d_model % 2:
            raise ValueError("d_model must be even")

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))

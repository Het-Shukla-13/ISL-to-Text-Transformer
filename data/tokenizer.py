"""Our own word-piece tokenizer, trained on the training sentences only.

Common words become one piece. Rare words are built from smaller pieces, so
nothing has to be thrown away as "unknown" and the vocabulary stays small.
"""
import re
import unicodedata

from tokenizers import Tokenizer as _Tokenizer
from tokenizers import decoders, models, pre_tokenizers, trainers

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]


def clean_text(text):
    """Lowercase, unify quotes and tidy up spaces."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = text.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"}))
    return re.sub(r"\s+", " ", text).strip()


class Tokenizer:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    @classmethod
    def train(cls, sentences, vocab_size):
        tokenizer = _Tokenizer(models.BPE(unk_token="<unk>"))
        # Metaspace marks where words start, so decoding restores the spaces.
        # Punctuation splitting makes "it" and "it." share the piece "it".
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [pre_tokenizers.Metaspace(), pre_tokenizers.Punctuation()])
        tokenizer.decoder = decoders.Metaspace()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, special_tokens=SPECIAL, show_progress=False)
        tokenizer.train_from_iterator(map(clean_text, sentences), trainer)
        return cls(tokenizer)

    def encode(self, text, max_tokens=None):
        """Sentence -> [<bos>, pieces..., <eos>], shortened to max_tokens."""
        ids = self._tokenizer.encode(clean_text(text), add_special_tokens=False).ids
        if max_tokens is not None:
            ids = ids[:max_tokens - 2]
        return [BOS, *ids, EOS]

    def decode(self, ids):
        """Pieces -> sentence. Stops at the first <eos>."""
        kept = []
        for i in map(int, ids):
            if i == EOS:
                break
            if i not in (PAD, BOS):
                kept.append(i)
        return self._tokenizer.decode(kept, skip_special_tokens=False)

    def pieces(self, ids):
        return [self._tokenizer.id_to_token(int(i)) for i in ids]

    def __len__(self):
        return self._tokenizer.get_vocab_size()

    def save(self, path):
        self._tokenizer.save(str(path))

    @classmethod
    def load(cls, path):
        return cls(_Tokenizer.from_file(str(path)))

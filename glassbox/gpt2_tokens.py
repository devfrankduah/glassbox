# Vendored from cleave (https://github.com/devfrankduah/cleave): cleave/gpt2.py
# at commit 1880e172d41d5ddb73b44ac1403d12cd900fda36, copied unchanged below this
# note. Fix bugs in cleave first, then copy the file again and update the
# commit here.
"""
gpt2.py: read GPT-2's published merges, and give the token ids GPT-2 gives.

A tokenizer that cleave trains has cleave's own ids. GPT-2's ids come from merges
OpenAI learned and published, in a file of 50,000 lines such as `h e` or `Ġ t`. To
get the same ids, three things have to be GPT-2's:

  the merges       read from that file, in its order
  the first 256    single bytes. GPT-2 numbers the printable ones first, so `!` is
                   0 and the byte 0x00 is 188. In cleave, a byte's id is its value
  the split        letters, numbers and everything else are three kinds of piece,
                   while cleave's own pattern keeps letters and numbers together

The merging itself is the code in bpe.py, unchanged.

    python -m cleave.gpt2 "Hello world"

downloads the file (456 KB) the first time, checks it, and prints the tokens.
"""

from __future__ import annotations

import functools
import hashlib
import pathlib
import re
import sys
import unicodedata
import urllib.request

from .bpe import BPETokenizer

MERGES_URL = "https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/vocab.bpe"
MERGES_SHA256 = "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"
MERGES_FILE = "gpt2-merges.bpe"
END_OF_TEXT = "<|endoftext|>"

# Unicode's White_Space characters. Python's own \s also takes U+001C to U+001F,
# which GPT-2's pattern doesn't.
_SPACE = r"\t-\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"


def _ranges(kind):
    """Every character whose Unicode category starts with `kind` ("L" for letters,
    "N" for numbers), as the inside of a regex character class. `re` has no \\p{L}."""
    ranges = []
    for code in range(sys.maxunicode + 1):
        if unicodedata.category(chr(code))[0] == kind:
            if ranges and ranges[-1][1] == code - 1:
                ranges[-1][1] = code
            else:
                ranges.append([code, code])
    return "".join(f"\\U{first:08x}-\\U{last:08x}" for first, last in ranges)


@functools.cache       # reading all of Unicode takes a tenth of a second or more
def split_pattern():
    """GPT-2's split pattern, which it writes as
    's|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+
    A run of spaces before a word leaves its last space to the word."""
    letter, number = _ranges("L"), _ranges("N")
    return re.compile(f"'(?:[sdmt]|ll|ve|re)| ?[{letter}]+| ?[{number}]+"
                      f"| ?[^{_SPACE}{letter}{number}]+|[{_SPACE}]+(?![^{_SPACE}])|[{_SPACE}]+")


def _byte_characters():
    """The character that stands for each byte in the file, in the order of GPT-2's
    ids. A printable byte is itself. The other 68 are U+0100 and up, so that a space
    is Ġ and no line in the file has a blank inside a token."""
    printable = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    rest = [byte for byte in range(256) if byte not in printable]
    return {byte: chr(byte) for byte in printable} | {
        byte: chr(256 + i) for i, byte in enumerate(rest)}


class GPT2Tokenizer(BPETokenizer):
    """GPT-2's tokenizer. Get one with `GPT2Tokenizer.load(path)`.

    It encodes and decodes like any BPETokenizer. `<|endoftext|>` in a text becomes
    its one id, 50256, so take it out of a text you don't trust. The vocabulary is
    fixed, so it can't be trained or saved."""

    def __init__(self, merges):
        super().__init__()
        characters = _byte_characters()
        self._byte_ids = {byte: i for i, byte in enumerate(characters)}
        self.vocab = {i: bytes([byte]) for byte, i in self._byte_ids.items()}
        ids = {character: self._byte_ids[byte] for byte, character in characters.items()}
        for new_id, (left, right) in enumerate(merges, start=256):
            self.merges[ids[left], ids[right]] = new_id
            self.vocab[new_id] = self.vocab[ids[left]] + self.vocab[ids[right]]
            ids[left + right] = new_id
        self.specials = {END_OF_TEXT: len(self.vocab)}
        self._pieces_seen = {}

    @classmethod
    def load(cls, path):
        """Read a merges file: a `#version` line, then one merge on each line."""
        lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
        merges = [tuple(line.split(" ")) for line in lines
                  if line and not line.startswith("#version")]
        try:
            return cls(merges)
        except (KeyError, ValueError) as error:
            raise ValueError(f"{path} isn't a file of GPT-2 merges: {error}") from error

    def train(self, text, vocab_size, verbose=False):
        raise TypeError("GPT-2's vocabulary is fixed. Train a BPETokenizer instead")

    def save(self, path):
        raise TypeError("GPT-2's vocabulary is fixed. Keep the merges file instead")

    def _pieces(self, text):
        return split_pattern().findall(text)

    def _encode_piece(self, piece):
        # Words repeat, so remember each one.
        # shortcut: this never forgets, so clear it if one process reads many gigabytes
        ids = self._pieces_seen.get(piece)
        if ids is None:
            ids = self._apply_merges([self._byte_ids[byte] for byte in piece.encode("utf-8")])
            self._pieces_seen[piece] = ids
        return ids


def fetch_merges(path=MERGES_FILE):
    """Download GPT-2's merges to `path` unless they're there already. Either way,
    check that they're the published ones."""
    path = pathlib.Path(path)
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(MERGES_URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != MERGES_SHA256:
        raise ValueError(f"{path if path.exists() else MERGES_URL} isn't GPT-2's published "
                         "merges: its SHA-256 is different")
    if not path.exists():
        path.write_bytes(data)
    return path


def main():
    text = " ".join(sys.argv[1:]) or "The quick brown fox jumps over 13 lazy dogs."
    tokenizer = GPT2Tokenizer.load(fetch_merges())
    ids = tokenizer.encode(text)
    print("|".join(tokenizer.token_str(i) for i in ids))
    print(ids)
    assert tokenizer.decode(ids) == text


if __name__ == "__main__":
    main()

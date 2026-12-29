# Vendored from cleave (https://github.com/devfrankduah/cleave): cleave/bpe.py
# at commit 1880e172d41d5ddb73b44ac1403d12cd900fda36, copied unchanged below this
# note. Fix bugs in cleave first, then copy the file again and update the
# commit here.
"""
bpe.py: byte-level Byte-Pair Encoding, from scratch, pure standard library.

WHAT A TOKENIZER DOES, AND WHY BPE WON
--------------------------------------
A language model can't read text; it reads integers. A tokenizer is the map
between the two. The naive options are both bad: one token per character makes
sequences painfully long, and one token per word can't handle a word it never
saw (and explodes the vocabulary). Byte-Pair Encoding (BPE) threads the needle.
It starts from the 256 raw bytes and repeatedly fuses the most frequent adjacent
pair into a new token. Common chunks ("the", " and", "ing") become single
tokens; rare or unseen text still decomposes into smaller known pieces, all the
way down to individual bytes if need be. That's why essentially every modern LLM
(GPT, Llama, and friends) tokenizes with some flavor of BPE.

THE BYTE-LEVEL TRICK (the part most toy versions get wrong)
-----------------------------------------------------------
We do BPE over UTF-8 *bytes*, not characters. Every possible input (English,
Chinese, emoji, a corrupted file) is just a sequence of bytes in 0..255, and
all 256 of those are base tokens. So there is no such thing as an "unknown
character": anything encodes, and decoding is exact. `decode(encode(text))`
returns `text` byte-for-byte, always. That lossless round-trip is the core
correctness property of this project, and the tests hammer it with the nastiest
Unicode they can find.

PRE-TOKENIZATION
----------------
Before merging, we split text into chunks with a regex so that merges stay
inside sensible units (a word, a run of spaces, a run of punctuation) and never,
say, glue the end of one word to the start of the next across a space. This
mirrors what GPT-2 does; ours is a simplified, dependency-free version of that
pattern (the real one needs the third-party `regex` module for \\p{L}). It's a
faithful approximation, and it never affects losslessness,
because the chunks are contiguous and concatenate back to the exact input.
"""

from __future__ import annotations

import json
import re

# A simplified, GPT-2-style pre-tokenization pattern using only the stdlib `re`.
# It tiles ANY string completely (every character is a word char, a whitespace
# char, or neither -> punctuation), so joining the pieces reproduces the input.
#   'contraction  | optional-space + word | optional-space + punctuation | spaces
_PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\w+| ?[^\s\w]+|\s+""", re.UNICODE)


def _get_pair_counts(seqs, counts=None):
    """Count how often each adjacent token pair occurs across all sequences."""
    counts = {} if counts is None else counts
    for seq in seqs:
        for pair in zip(seq, seq[1:]):
            counts[pair] = counts.get(pair, 0) + 1
    return counts


def _merge(seq, pair, new_id):
    """Return a copy of `seq` with every occurrence of `pair` replaced by
    `new_id`. This is the one operation BPE does over and over, in both training
    (fuse the winning pair everywhere) and encoding (apply a learned merge)."""
    out = []
    i = 0
    a, b = pair
    n = len(seq)
    while i < n:
        # if the next two tokens are exactly this pair, fuse them
        if i < n - 1 and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


class BPETokenizer:
    """A byte-level BPE tokenizer: train on a corpus, then encode/decode.

    State after training:
      merges    {(id_a, id_b): new_id}, the learned merges in creation order.
                The new_id doubles as the priority: lower id = learned earlier =
                applied first during encoding.
      vocab     {id: bytes}, what each token id expands to.
      specials  {str: id}, optional reserved whole-string tokens (e.g.
                "<|endoftext|>") that never get split or merged.
    """

    def __init__(self, special_tokens=None):
        # base vocab: the 256 raw byte values are tokens 0..255
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}
        self.specials = {}
        for i, tok in enumerate(dict.fromkeys(special_tokens or ())):
            tok.encode("utf-8")  # raises if it holds half of a surrogate pair, as encode() does
            self.specials[tok] = 256 + i  # reserve ids just above the bytes
        # merged tokens are numbered after any reserved special ids
        self._merge_base = 256 + len(self.specials)

    # ------------------------------------------------------------------ train
    def train(self, text, vocab_size, verbose=False):
        """Learn merges from `text` until the vocabulary reaches `vocab_size`.

        Algorithm: pre-tokenize, turn each chunk into its raw bytes, then
        repeatedly (a) count all adjacent pairs, (b) fuse the most frequent pair
        into a brand-new token, (c) rewrite the sequences with that fusion.
        Each pass adds exactly one token, so we run (vocab_size - 256 - #special)
        times.
        """
        if vocab_size < self._merge_base:
            raise ValueError(f"vocab_size must be >= {self._merge_base} "
                             f"(256 bytes + {len(self.specials)} special tokens)")
        num_merges = vocab_size - self._merge_base
        # start over, since merges from an earlier training would share their ids with the
        # new ones; and only replace them at the end, so a failed training changes nothing
        vocab = {i: bytes([i]) for i in range(256)}
        merges = {}

        # split off special-token strings so they're never merged into
        chunks = self._split_on_specials(text)
        seqs = []
        for chunk, is_special in chunks:
            if is_special:
                continue
            for piece in self._pieces(chunk):
                seqs.append(list(piece.encode("utf-8")))

        for i in range(num_merges):
            counts = _get_pair_counts(seqs)
            if not counts:
                break  # nothing left to merge (corpus fully collapsed)
            # winning pair; ties broken deterministically by the pair itself so
            # training is fully reproducible run to run
            best = max(counts, key=lambda p: (counts[p], p))
            new_id = self._merge_base + i
            merges[best] = new_id
            vocab[new_id] = vocab[best[0]] + vocab[best[1]]
            seqs = [_merge(s, best, new_id) for s in seqs]
            if verbose and (i < 5 or i % 50 == 0):
                shown = vocab[new_id].decode("utf-8", errors="replace")
                print(f"  merge {i:4d}: {best} -> {new_id}  ({shown!r}, "
                      f"count {counts[best]})")
        self.vocab, self.merges = vocab, merges
        return self

    # ----------------------------------------------------------------- encode
    def encode(self, text):
        """Text -> list of token ids. Special-token strings map straight to their
        reserved id; everything else is pre-tokenized and BPE-merged."""
        ids = []
        for chunk, is_special in self._split_on_specials(text):
            if is_special:
                ids.append(self.specials[chunk])
            else:
                for piece in self._pieces(chunk):
                    ids.extend(self._encode_piece(piece))
        return ids

    def _pieces(self, text):
        """Pre-tokenize: the pieces of `text` that merges can't cross, in order."""
        return _PAT.findall(text)

    def _encode_piece(self, piece):
        """BPE a single pre-token, starting from its bytes."""
        return self._apply_merges(list(piece.encode("utf-8")))

    def _apply_merges(self, seq):
        """Keep applying the highest-priority learned merge that still appears in
        `seq`, until none do."""
        while len(seq) >= 2:
            pairs = set(zip(seq, seq[1:]))
            # among present pairs, pick the one learned earliest (lowest new_id).
            # a pair we never learned has "infinite" rank and is ignored.
            best = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best not in self.merges:
                break
            seq = _merge(seq, best, self.merges[best])
        return seq

    # ----------------------------------------------------------------- decode
    def decode(self, ids):
        """Token ids -> text. Each id expands to its bytes (specials to empty by
        default handling below), the bytes concatenate, and we UTF-8 decode. For
        ids produced by encode(), this reconstructs the original string exactly.
        """
        rev_special = {i: s for s, i in self.specials.items()}
        out = bytearray()
        for i in ids:
            if i in rev_special:
                out.extend(rev_special[i].encode("utf-8"))
            else:
                piece = self.vocab.get(i)
                if piece is None:
                    # A bogus/out-of-range id has no bytes to expand to. Fail with
                    # a clear message naming the id and the valid range, rather
                    # than surfacing a raw KeyError from the dict lookup. (This is
                    # a bad *id*; genuinely undecodable *bytes* are still handled
                    # below by errors="replace".)
                    max_id = max(self.vocab)
                    if rev_special:
                        max_id = max(max_id, max(rev_special))
                    raise ValueError(
                        f"decode got unknown token id {i}; "
                        f"valid ids are 0..{max_id}")
                out.extend(piece)
        # errors="replace" is only a guard for decoding an arbitrary/partial id
        # stream; a full encode->decode cycle never triggers it.
        return bytes(out).decode("utf-8", errors="replace")

    # ------------------------------------------------------------- specials io
    def _split_on_specials(self, text):
        """Yield (chunk, is_special) segments, splitting on any special-token
        strings so they can be handled atomically. No specials -> one chunk."""
        if not self.specials:
            return [(text, False)]
        # longest specials first, so overlapping names match greedily
        pat = "(" + "|".join(re.escape(s) for s in
                              sorted(self.specials, key=len, reverse=True)) + ")"
        out = []
        for part in re.split(pat, text):
            if part == "":
                continue
            out.append((part, part in self.specials))
        return out

    # -------------------------------------------------------------- utilities
    @property
    def vocab_size(self):
        return len(self.vocab) + len(self.specials)

    def token_str(self, token_id):
        """Human-readable form of a token (bytes decoded, unknown bytes shown)."""
        rev_special = {i: s for s, i in self.specials.items()}
        if token_id in rev_special:
            return rev_special[token_id]
        return self.vocab[token_id].decode("utf-8", errors="replace")

    def token_bytes(self, token_id):
        """Raw bytes a token expands to: exactly what decode() emits for this id.
        Its length is the token's TRUE byte size, independent of how token_str
        renders it (a single raw byte like 0x80 shows as the 3-byte U+FFFD glyph
        but is still one byte here)."""
        rev_special = {i: s for s, i in self.specials.items()}
        if token_id in rev_special:
            return rev_special[token_id].encode("utf-8")
        return self.vocab[token_id]

    def compression_ratio(self, text):
        """Bytes per token: how much the tokenizer compresses this text.
        Higher is better (fewer tokens for the same content)."""
        n_bytes = len(text.encode("utf-8"))
        n_tokens = len(self.encode(text))
        return n_bytes / n_tokens if n_tokens else 0.0

    # --------------------------------------------------------------- save/load
    def save(self, path):
        """Persist the tokenizer as JSON (merges + specials are enough to rebuild
        the whole vocab deterministically)."""
        data = {
            "merges": [[a, b, nid] for (a, b), nid in self.merges.items()],
            "specials": self.specials,
            "merge_base": self._merge_base,
        }
        encoded = json.dumps(data, ensure_ascii=False, indent=0).encode("utf-8")
        with open(path, "wb") as f:   # opening it empties the file
            f.write(encoded)
        return path

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        tok.specials = {s: int(i) for s, i in data["specials"].items()}
        tok._merge_base = data["merge_base"]
        tok.merges = {}
        # rebuild vocab by replaying merges in id order
        for a, b, nid in sorted(data["merges"], key=lambda r: r[2]):
            tok.merges[(a, b)] = nid
            tok.vocab[nid] = tok.vocab[a] + tok.vocab[b]
        return tok

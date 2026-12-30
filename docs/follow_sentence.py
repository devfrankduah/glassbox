"""Follows one sentence through the real GPT-2, for docs/one-sentence.md.

    python docs/follow_sentence.py run      loads GPT-2 (548 MB the first time) and writes one-sentence.json
    python docs/follow_sentence.py          draws the page's pictures from that file
"""

import html
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
NUMBERS = HERE / "one-sentence.json"
SENTENCE = "When Mary and John went to the store, John gave a drink to"
SWAPPED = "When Mary and John went to the store, Mary gave a drink to"
SHOWN = 64          # of a token's 768 numbers
HEADS = ((11, 8), (12, 11), (11, 1))    # the two that look at Mary the most, and one that helps her
WIDE, EDGE = 860, 24
BLUE, ORANGE, INK, QUIET, CARD, EMPTY = "#338ced", "#e76624", "#f3f1ea", "#a9adbb", "#1d1f2b", "#2c2f3e"


def run():
    import numpy as np

    from glassbox.gpt2 import FOLDER, fetch_weights, load_gpt2
    from glassbox.gpt2_tokens import GPT2Tokenizer, fetch_merges

    folder = pathlib.Path(FOLDER)
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer = GPT2Tokenizer.load(fetch_merges(folder / "merges.bpe"))
    model = load_gpt2(fetch_weights(folder / "model.safetensors"))

    def likely(logits):
        """What the model makes of the scores for the next token: every token's probability."""
        odds = np.exp(logits - logits.max())
        return odds / odds.sum()

    def best(chances, count):
        return [[tokenizer.decode([int(i)]), round(float(chances[i]), 4)] for i in np.argsort(-chances)[:count]]

    ids = tokenizer.encode(SENTENCE)
    names = {name: tokenizer.encode(name)[0] for name in (" Mary", " John")}
    logits, _ = model.forward(np.array([ids]))
    chances = likely(logits[0, -1])
    mary = ids.index(names[" Mary"])
    heads = [{"layer": layer, "head": number, "looks at": [round(float(x), 4) for x in head.att[0, -1]]}
             for layer, block in enumerate(model.blocks, 1) for number, head in enumerate(block.attn.heads, 1)]
    rounds = []         # the best guess if the model had to stop after each layer
    for at, x in enumerate(model.residuals):
        early = likely(model.ln_f.forward(x[:, -1:])[0, 0] @ model.tok_emb.T)
        rounds.append({"layers": at, "best": best(early, 1)[0],
                       **{name.strip(): round(float(early[i]), 4) for name, i in names.items()},
                       "place of Mary": int((early > early[names[" Mary"]]).sum()) + 1})
    for row in heads:   # the same sentence again, with one head switched off
        head = model.blocks[row["layer"] - 1].attn.heads[row["head"] - 1]
        head.forward = lambda x, size=head.head_dim: np.zeros((*x.shape[:2], size), x.dtype)
        without = likely(model.forward(np.array([ids]))[0][0, -1])
        del head.forward        # back to the class's own
        row.update({f"{name.strip()} without it": round(float(without[i]), 4) for name, i in names.items()})
    more = list(ids)
    for _ in range(12):
        more.append(int(np.argmax(model.forward(np.array([more]))[0][0, -1])))
    found = {
        "sentence": SENTENCE, "tokens": [[tokenizer.decode([i]), i] for i in ids],
        "vocabulary": len(model.tok_emb), "width": model.tok_emb.shape[1],
        "numbers of Mary": [round(float(x), 3) for x in model.tok_emb[names[" Mary"]][:SHOWN]],
        "place of Mary": mary, "heads": heads, "rounds": rounds, "next": best(chances, 10), "goes on": tokenizer.decode(more[len(ids):]),
    }
    swapped, _ = model.forward(np.array([tokenizer.encode(SWAPPED)]))
    found["swapped"] = {"sentence": SWAPPED, "next": best(likely(swapped[0, -1]), 5)}
    rows = {key: "[\n  " + ",\n  ".join(map(json.dumps, value)) + "\n ]" if key in ("tokens", "heads", "rounds")
            else json.dumps(value) for key, value in found.items()}
    NUMBERS.write_text("{\n " + ",\n ".join(f'"{key}": {row}' for key, row in rows.items()) + "\n}\n", encoding="utf-8")
    print(NUMBERS.read_text(encoding="utf-8"))


def text(x, y, words, size=13, color=INK, anchor="start", more=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}"{more}>{html.escape(words)}</text>'


def box(x, y, width, height, color, opacity=1.0, radius=3):
    faint = f' fill-opacity="{opacity:.3f}"' if opacity < 1 else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" rx="{radius}" fill="{color}"{faint}/>'


def card(title, height, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDE} {height}" width="{WIDE}" height="{height}" role="img" '
            f'font-family="system-ui, \'Segoe UI\', Helvetica, Arial, sans-serif">\n<title>{html.escape(title)}</title>\n'
            f'<rect width="100%" height="100%" rx="6" fill="{CARD}"/>\n' + "\n".join(parts) + "\n</svg>\n")


def percent(share):
    return f"{share:.0%}" if share >= 0.01 else "under 1%"


def pieces(found):
    """The sentence's pieces with their numbers in the list, and what " Mary" starts as."""
    tokens, step = found["tokens"], (WIDE - 2 * EDGE) / len(found["tokens"])
    parts = [text(EDGE, 34, f"The sentence in {len(tokens)} pieces, and each one's number in GPT-2's list")]
    for at, (word, number) in enumerate(tokens):
        x, mary = EDGE + at * step, at == found["place of Mary"]
        parts += [box(x + 2, 50, step - 4, 34, BLUE if mary else EMPTY), text(x + step / 2, 72, word.strip(), anchor="middle"),
                  text(x + step / 2, 102, str(number), 12, QUIET, "middle")]
    numbers, size = found["numbers of Mary"], (WIDE - 2 * EDGE) / 32
    middle, most = EDGE + (found["place of Mary"] + 0.5) * step, max(map(abs, found["numbers of Mary"]))
    parts += [f'<path d="M{middle:.1f} 110V132" stroke="{QUIET}" fill="none"/>',
              text(EDGE, 152, f"Mary becomes {found['width']} numbers. These are the first {len(numbers)}: "
                              "blue is above zero, orange is below, and brighter is further from it.")]
    for at, number in enumerate(numbers):
        x, y = EDGE + at % 32 * size, 166 + at // 32 * size
        parts += [box(x + 1, y + 1, size - 2, size - 2, EMPTY, radius=2),
                  box(x + 1, y + 1, size - 2, size - 2, BLUE if number > 0 else ORANGE, abs(number) / most, 2)]
    return card("The sentence cut into 14 pieces, and the first 64 of the 768 numbers that Mary becomes", 236, parts)


def looks(found):
    """Where three heads look from the last piece, and Mary's chance with each of them switched off."""
    tokens, left, right = found["tokens"], 150, 190
    step, before = (WIDE - 2 * EDGE - left - right) / len(tokens), dict(map(tuple, found["next"]))[" Mary"]
    parts = [text(EDGE, 34, "How much the last piece looks at each piece"),
             text(WIDE - EDGE, 34, "Mary's chance without this head", anchor="end")]
    for at, (word, _) in enumerate(tokens):
        x = EDGE + left + (at + 0.5) * step
        parts.append(text(x, 68, word.strip(), 12, INK if at == found["place of Mary"] else QUIET, "middle"))
    for row, (layer, number) in enumerate(HEADS):
        head = next(each for each in found["heads"] if (each["layer"], each["head"]) == (layer, number))
        y, without = 80 + row * 46, head["Mary without it"]
        parts.append(text(EDGE, y + 23, f"Layer {layer}, head {number}"))
        for at, share in enumerate(head["looks at"]):
            x = EDGE + left + at * step
            parts += [box(x + 1, y, step - 2, 36, EMPTY), box(x + 1, y, step - 2, 36, BLUE, share)]
            if share >= 0.1:
                parts.append(text(x + step / 2, y + 23, percent(share), 12, anchor="middle"))
        parts.append(text(WIDE - EDGE, y + 23, f"{'up' if without > before else 'down'} from {percent(before)} to {percent(without)}",
                          color=INK, anchor="end"))
    return card("Two heads look at Mary the most, and her chance goes up without them. A third looks at her less, and her "
                "chance goes down without it", 228, parts)


def layers(found):
    """The best guess after each layer, and how far up the list Mary is."""
    parts = [text(EDGE, 34, "Stopped after"), text(150, 34, "GPT-2's best guess, and how sure it is"),
             text(WIDE - EDGE, 34, "Mary's place in the list", anchor="end")]
    for at, row in enumerate(found["rounds"]):
        y, (word, chance) = 48 + at * 26, row["best"]
        mary = word == " Mary"
        parts += [text(EDGE, y + 16, "no layer" if not at else f"layer {at}", color=QUIET), text(150, y + 16, word.strip()),
                  box(250, y + 4, 370 * chance, 16, BLUE if mary else QUIET, 1 if mary else 0.55),
                  text(258 + 370 * chance, y + 16, percent(chance), 12, QUIET),
                  text(WIDE - EDGE, y + 16, f"{row['place of Mary']:,}", color=INK if row["place of Mary"] == 1 else QUIET, anchor="end")]
    return card("The best guess after each layer: them after layers 9 and 10, and Mary from layer 11 on", 400, parts)


def answers(found):
    """The likeliest next pieces for the sentence, and for the one with the names swapped."""
    half, parts = WIDE / 2, []
    for side, (said, rows) in enumerate((("... John gave a drink to", found["next"][:5]), ("... Mary gave a drink to", found["swapped"]["next"]))):
        left = EDGE + side * half
        parts.append(text(left, 34, said))
        for at, (word, chance) in enumerate(rows):
            y, name = 48 + at * 26, word in (" Mary", " John")
            parts += [text(left, y + 16, word.strip()), box(left + 60, y + 4, 480 * chance, 16, BLUE if name else QUIET, 1 if name else 0.55),
                      text(left + 68 + 480 * chance, y + 16, percent(chance), 12, QUIET)]
    return card("After John gave a drink to, Mary is the likeliest. After Mary gave a drink to, it's John", 194, parts)


PICTURES = {"one-sentence-pieces.svg": pieces, "one-sentence-looks.svg": looks, "one-sentence-layers.svg": layers,
            "one-sentence-next.svg": answers}


def main():
    if sys.argv[1:] == ["run"]:
        return run()
    found = json.loads(NUMBERS.read_text(encoding="utf-8"))
    for name, draw in PICTURES.items():
        (HERE / name).write_text(draw(found), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

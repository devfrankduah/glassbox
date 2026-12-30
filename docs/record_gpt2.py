"""Draws docs/gpt2-run.svg, the recording in the README, from docs/gpt2-run/*.txt. Those are what
the workflow gpt2.yml printed on GitHub, whole and unchanged.

    python docs/record_gpt2.py
"""

import html
import pathlib
import textwrap

HERE = pathlib.Path(__file__).resolve().parent
PICTURE = HERE / "gpt2-run.svg"
SECONDS = (6, 7, 9)         # for each scene
COLUMNS, ROWS, CHARACTER, ROW, EDGE = 115, 16, 7.25, 18, 20
WRITING = "the published GPT-2, writing 100 tokens after each prompt, 64-bit"
LAYERS = "the published GPT-2, 512 tokens of English, 64-bit"


def left_out(count):
    return f"[{count} lines left out]"


def part(lines, heading):
    """A heading of the comparison and the lines under it, and where they start and end."""
    start = lines.index(heading)
    end = next(i for i in range(start + 1, len(lines)) if not lines[i].startswith("  "))
    return start, end, lines[start:end]


def scenes():
    """[(what's said first, the lines on the screen)]. A line that isn't from the run says what's left out."""
    writing, comparison = ((HERE / "gpt2-run" / f"{name}.txt").read_text(encoding="utf-8").splitlines()
                           for name in ("writing", "comparison"))
    _, writing_ends, prompts = part(comparison, WRITING)
    layers_start, layers_end, layers = part(comparison, LAYERS)
    middle = [i for i, line in enumerate(layers) if "after layer " in line][1:-1]
    shown = layers[:middle[0]] + [left_out(len(middle))] + layers[middle[-1] + 1:]
    compare = "$ python tests/against_pytorch.py --gpt2"
    return [
        ("The GPT-2 that OpenAI published, with nothing installed but NumPy.",
         ['$ python -m glassbox.gpt2 "The three laws of robotics are"',
          *(row for line in writing for row in textwrap.wrap(line, COLUMNS) or [""])]),
        ("The same weights in Hugging Face's GPT-2, which runs on PyTorch. Do both write the same?",
         [compare, left_out(comparison.index(WRITING)), *prompts, left_out(len(comparison) - writing_ends)]),
        ("Each number is the largest difference anywhere, divided by the typical size of what's compared.",
         [compare, left_out(layers_start), *shown, left_out(len(comparison) - 1 - layers_end), comparison[-1]]),
    ]


def style(line):
    if line.startswith("$ "):
        return "command"
    if line.startswith("[") and line.endswith(" lines left out]"):
        return "left-out"
    return "agrees" if line == "everything agrees" else ""


def drawing():
    width, height = round(COLUMNS * CHARACTER + 2 * EDGE), (ROWS + 1) * ROW + 2 * EDGE
    total, start, groups, moves = sum(SECONDS), 0, [], []
    found = scenes()
    for i, ((said, lines), seconds) in enumerate(zip(found, SECONDS, strict=True)):
        rows, y = [f'<text class="said" y="{EDGE + 13}">{html.escape(said)}</text>'], EDGE + 13 + ROW + 8
        for line in lines:
            named = f' class="{style(line)}"' if style(line) else ""
            # "same" stands out, since it's the comparison's verdict on that line
            text = html.escape(line)
            if line.startswith("  same  "):
                text = f'  <tspan class="agrees">same</tspan>{text[6:]}'
            rows.append(f'<text{named} y="{y}">{text}</text>')
            y += ROW
        begin, end = 100 * start / total, 100 * (start + seconds) / total
        hidden = f"0%, {begin:.2f}% {{ opacity: 0 }} " if i else ""
        shown = f"{hidden}{begin + 0.01 * (i > 0):.2f}%, {end:.2f}% {{ opacity: 1 }}"
        gone = "" if i == len(found) - 1 else f" {end + 0.01:.2f}%, 100% {{ opacity: 0 }}"
        moves.append(f"@keyframes scene{i} {{ {shown}{gone} }}")
        groups.append(f'<g class="scene{i}">\n' + "\n".join(rows) + "\n</g>")
        start += seconds
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" xml:space="preserve">
<title>glassbox writes with GPT-2, and a comparison with PyTorch says that everything agrees</title>
<style>
text {{ font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace; fill: #c5c8d3; white-space: pre }}
.said {{ font: 14px system-ui, "Segoe UI", Helvetica, Arial, sans-serif; fill: #f3f1ea }}
.command {{ fill: #f3f1ea; font-weight: 600 }}
.left-out {{ font-family: system-ui, "Segoe UI", Helvetica, Arial, sans-serif; font-style: italic; fill: #9296a6 }}
.agrees {{ fill: #8fc7e8; font-weight: 600 }}
g {{ animation: {total}s step-end 3 forwards; transform: translateX({EDGE}px) }}
{chr(10).join(moves)}
{" ".join(f".scene{i} {{ animation-name: scene{i} }}" for i in range(len(found)))}
@media (prefers-reduced-motion: reduce) {{ g {{ animation: none }} g:not(:last-of-type) {{ display: none }} }}
</style>
<rect width="100%" height="100%" rx="6" fill="#1d1f2b"/>
{chr(10).join(groups)}
</svg>
'''


if __name__ == "__main__":
    PICTURE.write_text(drawing(), encoding="utf-8", newline="\n")

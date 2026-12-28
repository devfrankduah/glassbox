"""
interpret.py -- make the invisible visible: render what the model attends to.

WHY THIS MATTERS
----------------
The forward/backward code proves you can BUILD a transformer. This proves you
can REASON about one. Attention weights are the model's most interpretable
internal signal: for each token, the row of the attention matrix says "here is
how much I looked at each earlier token when deciding my output." Visualizing
that turns an abstract matrix into a plain-language insight: "this head in
layer 0 mostly attends to the immediately preceding character -- it learned
a 'previous token' pattern on its own."

We render each head's (T, T) attention matrix as an SVG heatmap: rows are query
positions (the token doing the looking), columns are key positions (the tokens
being looked at), and cell darkness is attention weight. Because the model is
causal, every map is lower-triangular -- itself a visual confirmation the mask
works. SVG (not a plotting library) keeps this dependency-free and embeddable,
same choice as the rest of the project.
"""

from __future__ import annotations

import warnings

import numpy as np


def _heat_color(w):
    """Map an attention weight in [0,1] to a color. Higher = more saturated.
    Uses a dark-teal ramp that reads well on a light card."""
    w = float(max(0.0, min(1.0, w)))
    # interpolate from near-white (low) to the accent teal (#0e7c86) at high
    r = int(round(247 - w * (247 - 14)))
    g = int(round(250 - w * (250 - 124)))
    b = int(round(252 - w * (252 - 134)))
    return f"rgb({r},{g},{b})"


def attention_svg(att_matrix, tokens, title=""):
    """Render one head's (T,T) attention matrix as an SVG heatmap.

    att_matrix: (T, T) numpy array, row-stochastic (each row sums to 1).
    tokens:     list of T short strings, the token at each position.
    """
    att = np.asarray(att_matrix)
    T = att.shape[0]
    tokens = [_short(t) for t in tokens][:T]

    cell = 26
    margin_left = 46      # room for row (query) labels
    margin_top = 44       # room for title + column (key) labels
    grid = T * cell
    W = max(margin_left + grid + 16, 24 + 8 * len(title))     # a long title needs more than the grid
    H = margin_top + grid + 30

    parts = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="ui-monospace, Menlo, Consolas, monospace">'
    )
    parts.append(f'<rect width="{W}" height="{H}" rx="10" fill="#ffffff"/>')
    parts.append(f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="10" '
                 f'fill="none" stroke="#e8e8ed"/>')
    if title:
        parts.append(f'<text x="12" y="20" font-size="13" font-weight="700" '
                     f'fill="#1d1d1f">{_esc(title)}</text>')

    # column (key) labels along the top
    for j, tok in enumerate(tokens):
        cx = margin_left + j * cell + cell / 2
        parts.append(f'<text x="{cx:.1f}" y="{margin_top-6}" font-size="10" '
                     f'text-anchor="middle" fill="#86868b">{_esc(tok)}</text>')

    # rows
    for i in range(T):
        ry = margin_top + i * cell
        # row (query) label on the left
        parts.append(f'<text x="{margin_left-8}" y="{ry+cell/2+3:.1f}" font-size="10" '
                     f'text-anchor="end" fill="#86868b">{_esc(tokens[i])}</text>')
        for j in range(T):
            w = att[i, j]
            rx = margin_left + j * cell
            parts.append(
                f'<rect x="{rx}" y="{ry}" width="{cell-1}" height="{cell-1}" '
                f'rx="2" fill="{_heat_color(w)}">'
                f'<title>query {i} ({tokens[i]!r}) &#8594; key {j} ({tokens[j]!r}): '
                f'{w:.2f}</title></rect>'
            )

    # axis captions
    parts.append(f'<text x="{margin_left+grid/2:.0f}" y="{H-10}" font-size="10" '
                 f'text-anchor="middle" fill="#86868b">key position (attended to) &#8594;</text>')
    parts.append('</svg>')
    return "".join(parts)


def summarize_head(att_matrix):
    """A plain-language read of what a head is doing, computed from its map.

    Heuristic, and labeled as such: we look at where attention concentrates
    relative to the diagonal. This gives a plain-language one-liner like
    'attends mostly to the previous token' -- a starting interpretation to
    verify, not a proof."""
    att = np.asarray(att_matrix)
    T = att.shape[0]
    if T < 2:
        return "too short to characterize"
    # for each query (skip position 0), how far back does most attention go?
    offsets = []
    for i in range(1, T):
        row = att[i, :i + 1]
        j = int(np.argmax(row))
        offsets.append(i - j)       # 0 = self, 1 = previous token, ...
    offsets = np.array(offsets)
    mean_off = offsets.mean()
    frac_prev = float(np.mean(offsets == 1))
    frac_self = float(np.mean(offsets == 0))
    frac_first = float(np.mean([int(np.argmax(att[i, :i+1])) == 0 for i in range(1, T)]))

    if frac_prev > 0.6:
        return f"looks mostly at the PREVIOUS token ({frac_prev*100:.0f}% of positions)"
    if frac_self > 0.6:
        return f"looks mostly at ITSELF ({frac_self*100:.0f}% of positions)"
    if frac_first > 0.6:
        return f"looks mostly at the FIRST token ({frac_first*100:.0f}% of positions)"
    return f"mixed attention (avg look-back {mean_off:.1f} positions)"


def _short(t):
    """Make a token printable in a tiny cell: show spaces/newlines as symbols."""
    if t == " ":
        return "\u2423"      # open-box (visible space)
    if t == "\n":
        return "\u21b5"      # return arrow
    if t == "\t":
        return "\u2192"
    return t


def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


# --------------------------------------------------------------------------
# Linear probes on the residual stream
# --------------------------------------------------------------------------

def residual_stream(model, idx):
    """The residual stream for token ids idx of shape (B, T): after the
    embeddings, then after each block. Returns n_layers + 1 arrays of shape
    (B, T, d_model); the last one, through the final norm and the head, gives
    forward()'s logits."""
    model.forward(idx)
    return list(model.residuals)


def fit_linear_probe(features, labels, l2=1e-3, max_iters=50):
    """Logistic regression fitted by Newton's method: a linear probe.

    features is (N, D), labels is (N,) of 0 and 1. Features are standardized
    with this training set's mean and spread, and the probe keeps them so it
    can score new data the same way. l2 is a ridge penalty per example (the
    bias isn't penalized); it keeps the fit finite when the classes separate.
    Stopping on a tiny step means the fit reached the optimum, since the
    penalized loss is strictly convex; running out of max_iters instead
    raises a RuntimeWarning. Returns {"w", "b", "mean", "std"}."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-8
    z = np.hstack([(x - mean) / std, np.ones((len(x), 1))])
    reg = l2 * len(y) * np.eye(z.shape[1])
    reg[-1, -1] = 0.0
    w = np.zeros(z.shape[1])
    for _ in range(max_iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(z @ w, -50, 50)))
        grad = z.T @ (p - y) + reg @ w
        hess = (z * (p * (1 - p))[:, None]).T @ z + reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    else:
        # an unsettled fit would otherwise be scored as if it were the layer's answer
        warnings.warn(f"fit_linear_probe did not converge in {max_iters} Newton steps, "
                      "so the probe may be far from the best fit", RuntimeWarning, stacklevel=2)
    return {"w": w[:-1], "b": float(w[-1]), "mean": mean, "std": std}


def probe_predict(probe, features):
    """0/1 predictions of a probe from fit_linear_probe."""
    x = np.asarray(features, dtype=np.float64)
    return (((x - probe["mean"]) / probe["std"]) @ probe["w"] + probe["b"] > 0).astype(np.int64)

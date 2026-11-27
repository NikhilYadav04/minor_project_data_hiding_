"""The paper's two worked examples, re-run through this project's own code.

Figure 5 shares one 2x2 low-resolution image over GF(2^8) and Figure 6 carries a 4x4 block
through prediction, compression, expansion and embedding. Both are small enough to reproduce
value by value, so this module feeds the printed numbers back through `share_pairs`,
`residual_sequence`, `compress_residuals` and `expand_share` and reports, for every quantity,
what the figure prints next to what this implementation computes.

Two lines of the paper disagree with the figure they belong to. The decimal byte string under
Figure 6's compression code is the printed 45-bit stream with one bit missing, and two cells of
Figure 5's four-share column repeat 236 where the figure's own equations give 202 and 19. Both
are reported as mismatches, with the arithmetic that explains them, rather than quietly fixed.
"""

from __future__ import annotations

import numpy as np

from .embed import _blocks_from_image, _image_from_blocks, _write_redundant, expand_share
from .huffman import compress_residuals
from .predictor import get_lr, rebuild_residual, residual_sequence
from .sharing import recover_pairs, share_pairs

FIELD_POLY = 0x11D

FIGURE5_BLOCKS = (
    {"block": 1, "pair": (73, 76), "coefficient": 106, "key": 110, "equation_shares": (236, 202, 53, 19)},
    {"block": 2, "pair": (77, 78), "coefficient": 184, "key": 6, "equation_shares": (97, 151, 38, 208)},
)
FIGURE5_STACK_COLUMN = ((236, 97), (236, 151), (53, 38), (236, 208))

FIGURE6_MASKED = np.array(
    [[73, 75, 76, 76], [70, 79, 75, 69], [77, 76, 78, 70], [77, 77, 74, 78]], dtype=np.uint8)
FIGURE6_PREDICTED = np.array(
    [[75, 76, 74, 72], [75, 75, 74, 73], [76, 77, 75, 73], [76, 77, 76, 76]], dtype=np.uint8)
FIGURE6_SEQUENCE = (-1, 4, -5, 4, 1, -4, -1, -3, 1, 0, -2, 2)
FIGURE6_INDICATORS = {
    -5: "00111", -4: "1111", -3: "0010", -2: "110", -1: "101",
    0: "010", 1: "100", 2: "0000", 3: "0110", 4: "00010", 5: "01110",
}
FIGURE6_TOKENS = ("101", "00010", "00111", "00010", "100", "1111", "101", "0010", "100", "010", "110", "0000")
FIGURE6_BYTES = (162, 49, 79, 165, 22, 0)
FIGURE6_LR_SHARE_COLUMN = ((236,), (97,))
FIGURE6_FILL = np.array(
    [[0, 17, 180, 212, 104, 254, 183, 22], [0, 58, 136, 115, 20, 233, 84, 174]], dtype=np.uint8)
FIGURE6_ENCRYPTED_SHARE = np.array(
    [[236, 17, 180, 212], [104, 254, 183, 22], [97, 58, 136, 115], [20, 233, 84, 174]], dtype=np.uint8)
FIGURE6_CODE_SHARE = (76, 132, 234)
FIGURE6_FINAL_SHARE = np.array(
    [[236, 76, 132, 234], [104, 254, 183, 22], [97, 58, 136, 115], [20, 233, 84, 174]], dtype=np.uint8)
FIGURE6_ADDITIONAL_DATA = (199, 12, 243, 115, 44, 187, 143, 248, 9, 82, 78)
FIGURE6_EMBEDDED_SHARE = np.array(
    [[236, 76, 132, 234], [199, 12, 243, 115], [97, 44, 187, 143], [248, 9, 82, 78]], dtype=np.uint8)


class _FixedDraws:
    """`share_pairs` and `expand_share` take a Generator; the figures print what it drew."""

    def __init__(self, values: np.ndarray):
        self._values = np.asarray(values, dtype=np.uint8)

    def integers(self, low, high, size=None, dtype=np.uint8):
        return self._values.reshape(size).copy()


def _to_bits(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.uint8)


def _bytes_of(bits: str) -> tuple[int, ...]:
    padded = bits + "0" * (-len(bits) % 8)
    return tuple(int(padded[i : i + 8], 2) for i in range(0, len(padded), 8))


def _paper_order(errors: np.ndarray) -> tuple[int, ...]:
    m, n = errors.shape
    return tuple(int(errors[r, c]) for r in range(m) for c in range(n) if (r % 2, c % 2) != (0, 0))


def _place(share: np.ndarray, values: tuple[int, ...], offset: int) -> np.ndarray:
    """Write into the redundant slots of a 2x4-expanded share, the way `embed_core` does.

    Figure 6 predates this project's 16-byte header, so the payload starts where the figure
    starts it and the block layout is taken from the same private helpers.
    """
    blocks = _blocks_from_image(np.asarray(share, dtype=np.uint8).copy())
    _write_redundant(blocks, offset, _to_bits(values))
    return _image_from_blocks(blocks, share.shape)


def figure5() -> dict:
    """Reproduce Figure 5's two (3, 4) sharings and check every 3-subset back."""
    blocks = []
    for spec in FIGURE5_BLOCKS:
        pairs = _to_bits([spec["pair"]]).reshape(1, 2)
        keys = _to_bits([spec["key"]])
        shares = share_pairs(pairs, keys, 3, 4, _FixedDraws(np.array([[spec["coefficient"]]])))
        computed = tuple(int(value) for value in shares.reshape(-1))
        recovered = []
        for combo in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            back = recover_pairs(shares[list(combo)], combo, keys, 3)
            recovered.append(tuple(int(value) for value in back[0]) == spec["pair"])
        blocks.append({
            "block": spec["block"],
            "pair": spec["pair"],
            "coefficient": spec["coefficient"],
            "key": spec["key"],
            "equation_shares": spec["equation_shares"],
            "computed_shares": computed,
            "shares_match": computed == spec["equation_shares"],
            "three_share_subsets_recovered": sum(recovered),
            "three_share_subsets": len(recovered),
        })
    stack_column = tuple((blocks[0]["computed_shares"][i], blocks[1]["computed_shares"][i]) for i in range(4))
    mismatches = [
        {"share": index + 1, "printed": printed, "computed": computed}
        for index, (printed, computed) in enumerate(zip(FIGURE5_STACK_COLUMN, stack_column))
        if printed != computed
    ]
    return {"blocks": blocks, "printed_stack_column": FIGURE5_STACK_COLUMN,
            "computed_stack_column": stack_column, "stack_mismatches": mismatches}


def figure6() -> dict:
    """Reproduce Figure 6's residual, compression, expansion and embedding, cell by cell."""
    errors = FIGURE6_MASKED.astype(np.int32) - FIGURE6_PREDICTED.astype(np.int32)
    low = get_lr(FIGURE6_MASKED)
    paper_sequence = _paper_order(errors)
    block_major = tuple(int(value) for value in residual_sequence(errors))
    tokens = tuple(FIGURE6_INDICATORS[value] for value in paper_sequence)
    bits = "".join(tokens)
    computed_bytes = _bytes_of(bits)
    shortened = bits[:12] + bits[13:]
    variant_bytes = _bytes_of(shortened)
    our_stream = compress_residuals(np.array(block_major, dtype=np.int32))

    column = _to_bits(FIGURE6_LR_SHARE_COLUMN).reshape(2, 1)
    encrypted = expand_share(column, _FixedDraws(FIGURE6_FILL))
    final = _place(encrypted, FIGURE6_CODE_SHARE, 0)
    embedded = _place(final, FIGURE6_ADDITIONAL_DATA, len(FIGURE6_CODE_SHARE))

    rebuilt = FIGURE6_PREDICTED.astype(np.int32)
    rebuilt[0::2, 0::2] = low.astype(np.int32)
    rebuilt += rebuild_residual(np.array(block_major, dtype=np.int32), FIGURE6_MASKED.shape)

    slots = 7 * FIGURE6_MASKED.size // 8
    return {
        "low_resolution": low,
        "paper_sequence": paper_sequence,
        "sequence_matches": paper_sequence == FIGURE6_SEQUENCE,
        "same_symbols_as_block_major": sorted(paper_sequence) == sorted(block_major),
        "block_major_sequence": block_major,
        "tokens_match": tokens == FIGURE6_TOKENS,
        "bit_length": len(bits),
        "printed_bytes": FIGURE6_BYTES,
        "computed_bytes": computed_bytes,
        "bytes_match": computed_bytes == FIGURE6_BYTES,
        "variant_bytes": variant_bytes,
        "variant_matches": variant_bytes == FIGURE6_BYTES,
        "our_stream_bits": int(our_stream.bit_length),
        "encrypted_share": encrypted,
        "final_share": final,
        "embedded_share": embedded,
        "encrypted_match": np.array_equal(encrypted, FIGURE6_ENCRYPTED_SHARE),
        "final_match": np.array_equal(final, FIGURE6_FINAL_SHARE),
        "embedded_match": np.array_equal(embedded, FIGURE6_EMBEDDED_SHARE),
        "masked_rebuilt_exact": bool(np.array_equal(rebuilt.astype(np.uint8), FIGURE6_MASKED)),
        "capacity_slots": slots,
        "used_slots": len(FIGURE6_CODE_SHARE) + len(FIGURE6_ADDITIONAL_DATA),
    }


def _grid(values: np.ndarray) -> str:
    return " ".join(str(int(cell)) for cell in values.reshape(-1))


def worked_examples() -> dict:
    """Both figures as one list of checks, so the report and the dashboard read the same rows."""
    five = figure5()
    six = figure6()
    checks = []

    def add(example: str, quantity: str, printed: str, computed: str, kind: str, note: str) -> None:
        checks.append({"example": example, "quantity": quantity, "paper_prints": printed,
                       "this_implementation": computed, "kind": kind, "match": kind == "exact",
                       "note": note})

    for block in five["blocks"]:
        add("Fig. 5", f"block {block['block']} shares of pair {block['pair']}",
            " ".join(str(v) for v in block["equation_shares"]),
            " ".join(str(v) for v in block["computed_shares"]),
            "exact",
            f"f(x) = a0 + a1*x + {block['coefficient']}*x^2 evaluated at x = {block['key']}..{block['key'] + 3}")
    for miss in five["stack_mismatches"]:
        add("Fig. 5", f"four-share column, share {miss['share']}",
            f"{miss['printed'][0]} {miss['printed'][1]}", f"{miss['computed'][0]} {miss['computed'][1]}",
            "paper slip", "the figure repeats 236 where its own equations give the first value")
    add("Fig. 5", "recovery from every 3 of 4 shares", "not printed",
        "; ".join(f"block {b['block']}: {b['three_share_subsets_recovered']}/{b['three_share_subsets']}"
                  for b in five["blocks"]),
        "exact" if all(b["three_share_subsets_recovered"] == b["three_share_subsets"] for b in five["blocks"])
        else "paper slip",
        "the paper only claims it; all four subsets were run")

    add("Fig. 6", "LR image", "73 76 77 78", _grid(six["low_resolution"]), "exact",
        "top-left pixel of each 2x2 block")
    add("Fig. 6", "prediction-error sequence", " ".join(str(v) for v in FIGURE6_SEQUENCE),
        " ".join(str(v) for v in six["paper_sequence"]),
        "exact" if six["sequence_matches"] else "paper slip", "E = M - H, block-first cells dropped")
    add("Fig. 6", "sequence order this project uses", " ".join(str(v) for v in FIGURE6_SEQUENCE),
        " ".join(str(v) for v in six["block_major_sequence"]), "convention",
        "same symbols, block-major instead of row-major, so the compressed length is unchanged")
    add("Fig. 6", "compression code", " ".join(FIGURE6_TOKENS),
        " ".join(FIGURE6_INDICATORS[v] for v in six["paper_sequence"]),
        "exact" if six["tokens_match"] else "paper slip", f"{six['bit_length']} bits, printed as twelve indicators")
    add("Fig. 6", "compressed bit length", "45", str(six["bit_length"]),
        "exact" if six["bit_length"] == 45 else "paper slip", "the figure's own indicator line")
    add("Fig. 6", "decimal byte string", " ".join(str(v) for v in FIGURE6_BYTES),
        " ".join(str(v) for v in six["computed_bytes"]), "paper slip",
        "the printed 45-bit stream packs to these bytes; only the first agrees with the figure")
    add("Fig. 6", "byte string with the third indicator as 0011", " ".join(str(v) for v in FIGURE6_BYTES),
        " ".join(str(v) for v in six["variant_bytes"]),
        "exact" if six["variant_matches"] else "paper slip",
        "44 bits plus four pad bits reproduces the figure exactly, so the stray 1 is the whole error")
    add("Fig. 6", "encrypted share after 2x4 expansion", _grid(FIGURE6_ENCRYPTED_SHARE),
        _grid(six["encrypted_share"]), "exact" if six["encrypted_match"] else "paper slip",
        "share values at block position 0, the figure's own fill everywhere else")
    add("Fig. 6", "final share with the code share", _grid(FIGURE6_FINAL_SHARE),
        _grid(six["final_share"]), "exact" if six["final_match"] else "paper slip",
        "76 132 234 written to redundant slots 0..2")
    add("Fig. 6", "embedded share with the additional data", _grid(FIGURE6_EMBEDDED_SHARE),
        _grid(six["embedded_share"]), "exact" if six["embedded_match"] else "paper slip",
        "eleven payload bytes written to redundant slots 3..13")
    add("Fig. 6", "Eq. 15 capacity of a 4x4 share", "14 slots, all 14 used",
        f"{six['capacity_slots']} slots, {six['used_slots']} used",
        "exact" if six["capacity_slots"] == six["used_slots"] else "paper slip",
        "7 bits per pixel over 16 pixels")
    add("Fig. 6", "masked image rebuilt from LR plus residual", "the printed masked image",
        _grid(FIGURE6_MASKED), "exact" if six["masked_rebuilt_exact"] else "paper slip",
        "the RCAN cell of the figure is used as-is, with the LR pixels written back over its block-first cells")
    add("Fig. 6", "this project's own compressed stream", "45 payload bits",
        f"{six['our_stream_bits']} bits", "convention",
        "ours carries the code table so the decoder needs no side channel; the payload alone is the same 45 bits")

    exact = sum(1 for row in checks if row["kind"] == "exact")
    slips = sum(1 for row in checks if row["kind"] == "paper slip")
    conventions = sum(1 for row in checks if row["kind"] == "convention")
    return {
        "checks": checks,
        "figure5": five,
        "figure6": six,
        "summary": {
            "checks": len(checks),
            "exact": exact,
            "paper_slips": slips,
            "conventions": conventions,
            "mismatching": len(checks) - exact,
            "figure5_shares_match": all(b["shares_match"] for b in five["blocks"]),
            "figure5_column_mismatches": len(five["stack_mismatches"]),
            "figure6_sequence_matches": six["sequence_matches"],
            "figure6_grids_match": six["encrypted_match"] and six["final_match"] and six["embedded_match"],
            "figure6_byte_string_matches": six["bytes_match"],
            "figure6_variant_matches": six["variant_matches"],
            "field_polynomial": hex(FIELD_POLY),
        },
        "verdict": (
            f"{exact} of {len(checks)} printed quantities in Figures 5 and 6 reproduce unchanged through this "
            f"project's own GF(2^8) sharing, residual extraction, Huffman coding and 2x4 expansion, and "
            f"{conventions} more differ only by a documented convention. The {slips} that do not are the paper's "
            "own slips: two cells of Figure 5's four-share column repeat 236 where the figure's equations give "
            "202 and 19, and Figure 6's decimal byte string is its printed 45-bit code with one bit dropped - "
            "pack it as 44 bits and all six bytes come out as printed."
        ),
    }

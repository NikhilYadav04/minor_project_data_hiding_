import numpy as np

from pss.worked_examples import (
    FIGURE6_ADDITIONAL_DATA,
    FIGURE6_BYTES,
    FIGURE6_CODE_SHARE,
    FIGURE6_EMBEDDED_SHARE,
    FIGURE6_ENCRYPTED_SHARE,
    FIGURE6_FINAL_SHARE,
    FIGURE6_MASKED,
    FIGURE6_SEQUENCE,
    FIGURE6_TOKENS,
    figure5,
    figure6,
    worked_examples,
)


def test_figure5_shares_come_out_of_our_own_galois_evaluation():
    report = figure5()
    assert [block["pair"] for block in report["blocks"]] == [(73, 76), (77, 78)]
    for block in report["blocks"]:
        assert block["shares_match"]
        assert block["three_share_subsets_recovered"] == block["three_share_subsets"] == 4


def test_figure5_four_share_column_repeats_236_where_its_equations_do_not():
    report = figure5()
    assert report["printed_stack_column"] == ((236, 97), (236, 151), (53, 38), (236, 208))
    assert report["computed_stack_column"] == ((236, 97), (202, 151), (53, 38), (19, 208))
    assert [(miss["share"], miss["printed"], miss["computed"]) for miss in report["stack_mismatches"]] == [
        (2, (236, 151), (202, 151)),
        (4, (236, 208), (19, 208)),
    ]


def test_figure6_residual_sequence_is_the_printed_one_and_ours_only_reorders_it():
    report = figure6()
    assert report["sequence_matches"]
    assert report["paper_sequence"] == FIGURE6_SEQUENCE
    assert report["same_symbols_as_block_major"]
    assert sorted(report["block_major_sequence"]) == sorted(FIGURE6_SEQUENCE)
    assert report["low_resolution"].tolist() == [[73, 76], [77, 78]]


def test_figure6_indicator_line_packs_to_45_bits_but_not_to_the_printed_bytes():
    report = figure6()
    assert FIGURE6_TOKENS == tuple("101 00010 00111 00010 100 1111 101 0010 100 010 110 0000".split())
    assert report["tokens_match"]
    assert report["bit_length"] == 45
    assert report["computed_bytes"] == (162, 56, 167, 210, 139, 0)
    assert not report["bytes_match"]
    assert report["variant_bytes"] == FIGURE6_BYTES
    assert report["variant_matches"]


def test_figure6_grids_are_reproduced_cell_for_cell_by_our_own_expansion():
    report = figure6()
    assert np.array_equal(report["encrypted_share"], FIGURE6_ENCRYPTED_SHARE)
    assert np.array_equal(report["final_share"], FIGURE6_FINAL_SHARE)
    assert np.array_equal(report["embedded_share"], FIGURE6_EMBEDDED_SHARE)
    assert report["encrypted_match"] and report["final_match"] and report["embedded_match"]


def test_figure6_fills_exactly_the_slots_equation_15_grants_a_4x4_share():
    report = figure6()
    assert report["capacity_slots"] == 7 * FIGURE6_MASKED.size // 8 == 14
    assert report["used_slots"] == len(FIGURE6_CODE_SHARE) + len(FIGURE6_ADDITIONAL_DATA) == 14
    assert report["masked_rebuilt_exact"]


def test_the_worked_examples_classify_every_quantity_and_explain_the_rest():
    report = worked_examples()
    kinds = [row["kind"] for row in report["checks"]]
    assert kinds.count("exact") == report["summary"]["exact"] == 13
    assert kinds.count("paper slip") == report["summary"]["paper_slips"] == 3
    assert kinds.count("convention") == report["summary"]["conventions"] == 2
    for row in report["checks"]:
        assert row["note"]
        assert row["match"] is (row["kind"] == "exact")
        if row["kind"] != "exact":
            assert row["paper_prints"] != row["this_implementation"]
    assert "Fig. 5" in {row["example"] for row in report["checks"] if not row["match"]}
    assert "four-share column" in report["verdict"]
    assert "45-bit" in report["verdict"]


def test_running_the_figures_twice_does_not_wear_away_the_printed_constants():
    first = [row["this_implementation"] for row in worked_examples()["checks"]]
    second = [row["this_implementation"] for row in worked_examples()["checks"]]
    assert first == second
    assert FIGURE6_ENCRYPTED_SHARE[0].tolist() == [236, 17, 180, 212]
    assert FIGURE6_MASKED[0].tolist() == [73, 75, 76, 76]

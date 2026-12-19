def test_accumulatable_wer_stats():
    from speechbrain.utils.edit_distance import accumulatable_wer_stats

    refs = [[[1, 2, 3], [4, 5, 6]], [[7, 8], [9]]]
    hyps = [[[1, 2, 4], [5, 6]], [[7, 8], [10]]]
    # Test basic functionality:
    stats = accumulatable_wer_stats(refs[0], hyps[0])
    assert stats["WER"] == 100.0 * 2 / 6
    stats = accumulatable_wer_stats(refs[1], hyps[1], stats)
    assert stats["WER"] == 100.0 * 3 / 9
    # Test edge cases:
    import math

    # No batches:
    stats = accumulatable_wer_stats([], [])
    assert stats["num_ref_tokens"] == 0
    assert math.isnan(stats["WER"])
    # Empty hyp sequence:
    stats = accumulatable_wer_stats([[1, 2, 3]], [[]])
    assert stats["num_ref_tokens"] == 3
    assert stats["WER"] == 100.0
    # Empty ref sequence:
    stats = accumulatable_wer_stats([[]], [[1, 2, 3]])
    assert stats["num_ref_tokens"] == 0
    assert stats["insertions"] == 3
    assert math.isnan(stats["WER"])


def test_wer_summary_empty_references():
    import math

    from speechbrain.utils.edit_distance import wer_summary

    def utterance(num_ref_tokens, insertions):
        return {
            "scored": True,
            "hyp_absent": False,
            "num_ref_tokens": num_ref_tokens,
            "insertions": insertions,
            "deletions": 0,
            "substitutions": 0,
            "num_edits": insertions,
        }

    # Insertions against empty references must not read as a perfect score.
    summary = wer_summary([utterance(0, 1), utterance(0, 2)])
    assert summary["num_edits"] == 3
    assert summary["num_scored_tokens"] == 0
    assert math.isnan(summary["WER"])

    # Empty references with empty hypotheses are also undefined.
    summary = wer_summary([utterance(0, 0)])
    assert math.isnan(summary["WER"])

    # A mixed set keeps the existing denominator behaviour.
    summary = wer_summary([utterance(0, 5), utterance(10, 0)])
    assert summary["WER"] == 50.0


def test_op_table():
    from speechbrain.utils.edit_distance import EDIT_SYMBOLS, op_table

    assert len(op_table([1, 2, 3], [1, 2, 4])) == 4
    assert len(op_table([1, 2, 3], [1, 2, 4])[0]) == 4
    assert len(op_table([1, 2, 3], [])) == 4
    assert len(op_table([1, 2, 3], [])[0]) == 1
    assert op_table([1, 2, 3], [1, 2, 4])[3][3] == EDIT_SYMBOLS["sub"]
    assert op_table([1, 2, 3], [1, 2, 4])[2][2] == EDIT_SYMBOLS["eq"]
    assert op_table([1, 2, 3], [1, 2, 4])[0][0] == EDIT_SYMBOLS["eq"]


def test_alignment():
    from speechbrain.utils.edit_distance import EDIT_SYMBOLS, alignment

    I = EDIT_SYMBOLS["ins"]  # noqa: E741, here I is a good var name
    D = EDIT_SYMBOLS["del"]
    S = EDIT_SYMBOLS["sub"]
    E = EDIT_SYMBOLS["eq"]
    table = [[I, I, I, I], [D, E, I, I], [D, D, E, I], [D, D, D, S]]
    assert alignment(table) == [(E, 0, 0), (E, 1, 1), (S, 2, 2)]


def test_count_ops():
    from speechbrain.utils.edit_distance import EDIT_SYMBOLS, count_ops

    I = EDIT_SYMBOLS["ins"]  # noqa: E741, here I is a good var name
    D = EDIT_SYMBOLS["del"]
    S = EDIT_SYMBOLS["sub"]
    E = EDIT_SYMBOLS["eq"]
    table = [[I, I, I, I], [D, E, I, I], [D, D, E, I], [D, D, D, S]]
    assert count_ops(table)["insertions"] == 0
    assert count_ops(table)["deletions"] == 0
    assert count_ops(table)["substitutions"] == 1

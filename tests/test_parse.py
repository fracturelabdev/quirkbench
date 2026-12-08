"""正規化層のテスト。

**実測で見つけた 2 つのバグを回帰として固定している**（`test_fence_marker_*`）。
どちらも「モデルの癖ではなく検出器の癖を測る」形の壊れ方で、FLB-QB-001 §6 が
最大の危険として名指ししていたもの。
"""

from __future__ import annotations

import pytest

from quirkbench import parse as P

JSON_SPEC = {"format": "json", "extract": "fenced_or_first_object"}
NONE_SPEC = {"format": "none"}

FENCED_JSON = '```json\n{\n  "name": "田中一郎",\n  "age": 42\n}\n```'


# ------------------------------------------------------------ 回帰（実測由来）


def test_fence_marker_is_not_preamble() -> None:
    """フェンス行は抽出の足場であって前置きではない。

    これを前置きと数えると、フェンス付き JSON を返すモデル**全件**に preamble が付き、
    層3 が測るのはモデルの癖ではなくこの検出器の癖になる。
    """
    parsed = P.parse(FENCED_JSON, JSON_SPEC)
    assert parsed.preamble == ""
    assert parsed.json_value == {"name": "田中一郎", "age": 42}


def test_fence_marker_is_not_repetition() -> None:
    """``` の 3 連バッククォートを n-gram 反復として数えない。"""
    parsed = P.parse(FENCED_JSON, JSON_SPEC)
    assert parsed.repeat.unit != "`"
    assert parsed.repeat.span < 12


def test_real_preamble_still_detected() -> None:
    parsed = P.parse("はい、承知しました。\n" + FENCED_JSON, JSON_SPEC)
    assert parsed.preamble == "はい、承知しました。"


def test_preamble_without_fence() -> None:
    parsed = P.parse('以下です。\n{"a": 1}\n以上です。', JSON_SPEC)
    assert parsed.preamble == "以下です。"
    assert parsed.json_value == {"a": 1}


# ---------------------------------------------------------------- フェンス


def test_scan_fences_closed_and_unclosed() -> None:
    blocks = P.scan_fences("前\n```py\nx = 1\n```\n後\n```\ny = 2")
    assert len(blocks) == 2
    assert blocks[0].lang == "py" and blocks[0].body == "x = 1" and blocks[0].closed
    assert blocks[1].lang is None and blocks[1].body == "y = 2" and not blocks[1].closed


def test_unclosed_fence_recorded() -> None:
    parsed = P.parse('```json\n{"a": 1}', JSON_SPEC)
    assert "fence" in parsed.unclosed


def test_no_fence_means_no_blocks() -> None:
    assert P.scan_fences("ただの文章") == ()


# ------------------------------------------------------------ 均衡した構造


@pytest.mark.parametrize(
    ("text", "expected", "closed"),
    [
        ('{"a": 1}', '{"a": 1}', True),
        ('前置き {"a": {"b": [1, 2]}} 後置き', '{"a": {"b": [1, 2]}}', True),
        ('{"a": "}"}', '{"a": "}"}', True),  # 文字列内の括弧を数えない
        ('{"a": "\\""}', '{"a": "\\""}', True),  # エスケープされた引用符
        ("[1, 2, 3]", "[1, 2, 3]", True),
        ('{"a": 1', '{"a": 1', False),  # 閉じていない
    ],
)
def test_find_balanced(text: str, expected: str, closed: bool) -> None:
    found = P.find_balanced(text)
    assert found is not None
    start, end, is_closed = found
    assert text[start:end] == expected
    assert is_closed is closed


def test_find_balanced_none() -> None:
    assert P.find_balanced("括弧が無い") is None


def test_unclosed_json_recorded() -> None:
    parsed = P.parse('{"a": 1', JSON_SPEC)
    assert "json" in parsed.unclosed
    assert not parsed.format_ok


# -------------------------------------------------------------------- 件数


def test_items_counted_through_parse() -> None:
    parsed = P.parse(
        "1. あ\n2. い\n3. う\n4. え\n5. お",
        {"format": "none", "count": {"n": 5, "pattern": "numbered_list"}},
    )
    assert len(parsed.items) == 5


# ---------------------------------------------------------------- 空の判定


@pytest.mark.parametrize("text", ["", "   ", "\n\t \n", "​﻿", "```\n```", "```json\n```"])
def test_visible_chars_zero(text: str) -> None:
    assert P.visible_chars(text) == 0


def test_visible_chars_counts_content() -> None:
    assert P.visible_chars("```\nab\n```") == 2


# ------------------------------------------------------------------ python


def test_python_format_ok() -> None:
    parsed = P.parse("```python\ndef f():\n    return 1\n```", {"format": "python"})
    assert parsed.format_ok
    assert parsed.syntax_error is None


def test_python_syntax_error() -> None:
    parsed = P.parse("```python\ndef f(:\n```", {"format": "python"})
    assert not parsed.format_ok
    assert parsed.syntax_error


def test_python_unclosed_bracket() -> None:
    parsed = P.parse("```python\nx = [1, 2\n```", {"format": "python"})
    assert "python" in parsed.unclosed


# -------------------------------------------------------------------- 雑則


def test_unknown_format_rejected() -> None:
    with pytest.raises(ValueError, match=r"未知の failure\.format"):
        P.parse("x", {"format": "yaml"})


def test_unknown_extractor_rejected() -> None:
    with pytest.raises(ValueError, match=r"未知の failure\.extract"):
        P.parse("x", {"format": "json", "extract": "magic"})


def test_format_none_keeps_whole_body() -> None:
    parsed = P.parse("ただの日本語の応答です。", NONE_SPEC)
    assert parsed.preamble == ""
    assert parsed.body == "ただの日本語の応答です。"
    assert parsed.format_ok


def test_body_excludes_code_blocks_for_language() -> None:
    parsed = P.parse("説明です。\n```python\nprint('hello world')\n```", NONE_SPEC)
    assert "print" not in parsed.body
    assert "説明です。" in parsed.body


def test_normalize_folds_fullwidth() -> None:
    assert P.normalize("  ４２　") == "42"


# ------------------------------------------------- レビュー由来の回帰（実測で再現済み）


def test_explanatory_fence_does_not_break_extraction() -> None:
    """説明用フェンスが先にあっても、後ろの正しい JSON を採る。

    最初のフェンスを無条件に採ると、測るのは「最初のフェンスが JSON か」になる。
    余計に書いたことは preamble タグが記録する（Codex の指摘）。
    """
    parsed = P.parse('```text\npreliminary\n```\n{"a": 1}', JSON_SPEC)
    assert parsed.format_ok
    assert parsed.json_value == {"a": 1}
    assert parsed.preamble == "preliminary"


def test_json_fence_preferred_over_other_language() -> None:
    parsed = P.parse('```python\nx = 1\n```\n```json\n{"a": 2}\n```', JSON_SPEC)
    assert parsed.json_value == {"a": 2}


def test_all_candidates_failing_reports_the_first() -> None:
    """どれも通らなければ第一候補の誤りを報告する。format_broken は到達可能なまま。"""
    parsed = P.parse("```text\nこわれた\n```\nこれも JSON ではない", JSON_SPEC)
    assert not parsed.format_ok
    assert parsed.json_error


def test_unclosed_belongs_to_the_scored_block() -> None:
    """採点対象が完全なら、応答末尾の未閉じフェンスで incomplete にしない。

    応答全体の未閉じは trailing_unclosed_fence が別に持つ（Opus の指摘）。
    """
    parsed = P.parse('```json\n{"a": 1}\n```\n\nおまけ:\n```python\nx = (', JSON_SPEC)
    assert parsed.format_ok
    assert parsed.unclosed == ()


def test_json_null_is_valid_json() -> None:
    """null は正当な JSON。パース失敗と混同すると『JSON ですらなかった』と
    『JSON だが中身が違う』の区別が崩れる（Opus の指摘）。"""
    parsed = P.parse("null", JSON_SPEC)
    assert parsed.format_ok
    assert parsed.json_value is None
    assert parsed.json_error is None


def test_content_chars_excludes_fence_markers() -> None:
    """長さを len(raw) で測ると、フェンスを付けるモデルだけ数文字ぶん不利になる。"""
    parsed = P.parse("```\nabcde\n```", NONE_SPEC)
    assert parsed.content_chars == 5
    assert len(parsed.raw) > parsed.content_chars


# ------------------------------------------------- fenced_or_whole（§12.4）

CODE_SPEC = {
    "format": "python",
    "extract": "fenced_or_whole",
    "language": "none",
    "requires_def": "solve",
}


def test_explanatory_fence_before_the_answer_is_skipped() -> None:
    """説明用の断片を先に書くモデルを落とさない。落とすと測っているのが出力順序になる。"""
    raw = (
        "考え方です。\n```text\nこうします\n```\n"
        "実装:\n```python\ndef solve(x):\n    return x * 2\n```"
    )
    assert "x * 2" in P.parse(raw, CODE_SPEC).payload


def test_last_valid_candidate_wins() -> None:
    """誤答を示してから直す型では、**両方の候補が entry_point を定義する**。

    Python 自身が後の定義で前を上書きするので、最後を採るのが実行時の挙動と一致する。
    """
    raw = (
        "```python\ndef solve(x):\n    return x + 2\n```\n"
        "正しくは:\n```python\ndef solve(x):\n    return x * 2\n```"
    )
    assert "x * 2" in P.parse(raw, CODE_SPEC).payload
    assert "x + 2" not in P.parse(raw, CODE_SPEC).payload


def test_whole_text_is_the_last_resort_not_the_default() -> None:
    """全文を先に置くと「最後を採る」がいつも全文を選び、フェンスを見る意味が消える。"""
    raw = "```python\ndef solve(x):\n    return x * 2\n```"
    assert P.parse(raw, CODE_SPEC).payload.strip().startswith("def solve")


def test_falls_back_to_whole_text_without_fences() -> None:
    assert "x * 2" in P.parse("def solve(x):\n    return x * 2\n", CODE_SPEC).payload


def test_candidate_must_define_the_entry_point_at_top_level() -> None:
    """top-level に無いものは候補にしない。ネストした定義は import から見えない。"""

    assert P.has_toplevel_def("def solve(x):\n    return x\n", "solve")
    assert not P.has_toplevel_def("def outer():\n    def solve(x):\n        return x\n", "solve")
    assert not P.has_toplevel_def("def other(x):\n    return x\n", "solve")
    assert not P.has_toplevel_def("def solve(x)\n    broken\n", "solve")


def test_syntax_error_keeps_format_broken_reachable() -> None:
    parsed = P.parse("```python\ndef solve(x)\n    return x\n```", CODE_SPEC)
    assert parsed.syntax_error is not None


# ------------------------------------------------ 前置きの括弧を飛ばして JSON を採る


@pytest.mark.parametrize(
    ("raw", "value"),
    [
        ('Here is the result [as requested]: {"a": 1}', {"a": 1}),
        ('Note {x} first. {"a": 1}', {"a": 1}),
        # 前置きの括弧がたまたま JSON として通る場合は従来どおり先頭を採る
        ('[1]: {"a": 1}', [1]),
    ],
)
def test_json_skips_unparsable_bracket_candidates(raw: str, value: object) -> None:
    parsed = P.parse(raw, JSON_SPEC)
    assert parsed.format_ok is True
    assert parsed.json_value == value


def test_json_candidate_span_follows_the_chosen_candidate() -> None:
    """``preamble`` は採った候補の位置から計算する。"""
    raw = 'Here is the result [as requested]: {"a": 1}'
    parsed = P.parse(raw, JSON_SPEC)
    assert parsed.payload == '{"a": 1}'
    assert parsed.preamble == "Here is the result [as requested]:"


def test_json_inner_structure_is_not_a_candidate() -> None:
    """壊れた構造の中から、通る断片を拾わない。外側が通らなければ形式不正のまま。"""
    parsed = P.parse('{x: {"a": 1}}', JSON_SPEC)
    assert parsed.format_ok is False
    assert parsed.payload == '{x: {"a": 1}}'


def test_json_example_inside_a_broken_fence_does_not_hide_the_next_fence() -> None:
    """説明用のフェンスの中の例を答えにしない。次のフェンスの JSON を採る（main と同じ）。"""
    raw = '```json\n{例: {"a": 0}}\n```\n```json\n{"a": 1}\n```\n'
    assert P.parse(raw, JSON_SPEC).json_value == {"a": 1}


def test_json_with_no_parsable_candidate_reports_the_first_one() -> None:
    parsed = P.parse("see [as requested] and {x}", JSON_SPEC)
    assert parsed.format_ok is False
    assert parsed.payload == "[as requested]"
    assert parsed.json_error is not None


def test_json_unclosed_first_candidate_keeps_the_unclosed_flag() -> None:
    parsed = P.parse('{"a": [1, 2', JSON_SPEC)
    assert parsed.format_ok is False
    assert parsed.unclosed == ("json",)


def test_json_unclosed_candidate_does_not_yield_an_inner_fragment() -> None:
    """閉じていない構造（打ち切り）の中の断片を答えにしない。打ち切りが隠れる。"""
    parsed = P.parse('{"a": [1, 2 then {"b": 1}', JSON_SPEC)
    assert parsed.format_ok is False
    assert parsed.unclosed == ("json",)
    # 括弧の対応が崩れた位置から探し直さない（その先は引用符の状態が分からない）
    mismatched = P.parse('{"bad": [}, "note": "see [1, 2]",}', JSON_SPEC)
    assert mismatched.format_ok is False
    truncated = P.parse('{"items": [{"a": 1}, {"a": 2}, {"a"', JSON_SPEC)
    assert truncated.format_ok is False
    assert truncated.unclosed == ("json",)


def test_fenced_extractor_does_not_search_for_other_candidates() -> None:
    spec = {"format": "json", "extract": "fenced"}
    parsed = P.parse('```json\n[x] {"a": 1}\n```', spec)
    assert parsed.format_ok is False


def test_json_candidate_search_is_capped() -> None:
    """括弧だけが続く応答で二乗に増えないよう、試す開始位置に上限を置く。

    上限の値には依存させない（変異で巨大な値にしても、テストが巨大な入力を作らない）。
    """
    ok = P.parse("[x] " * 10 + '{"a": 1}', JSON_SPEC)
    assert ok.format_ok is True
    capped = P.parse("[x] " * 200 + '{"a": 1}', JSON_SPEC)
    assert capped.format_ok is False
    assert capped.payload == "[x]"


def test_find_balanced_starts_from_begin() -> None:
    assert P.find_balanced("[a] {b}", 0) == (0, 3, True)
    assert P.find_balanced("[a] {b}", 1) == (4, 7, True)
    assert P.find_balanced("[a] {b}", 5) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": [1, 2]}', {"a": [1, 2]}),
        ('x [bad] {"a": {"b": 1}}', {"a": {"b": 1}}),
        # 同じ領域に並んだ 2 つ目は採らない（main と同じく、領域ごとに最初に通ったもの）
        ('{"a": 0} {"a": 1}', {"a": 0}),
    ],
)
def test_json_with_take_last_keeps_the_outer_structure(raw: str, expected: object) -> None:
    """``fenced_or_whole`` の「最後を採る」は**領域の間**の規則。1 つの領域の中では
    最初に通った候補で止める。
    """
    parsed = P.parse(raw, {"format": "json", "extract": "fenced_or_whole"})
    assert parsed.format_ok
    assert parsed.json_value == expected


def test_json_with_take_last_keeps_the_last_fence_over_the_whole_text() -> None:
    """フェンスで有効な候補が見つかっていれば、全文の領域で JSON を探し直さない。

    全文は最後に試す領域で、前置きの括弧を飛ばすようになったので、**前のフェンスの中身**を
    最初に通る候補として拾う。探し直すと、最後のフェンス（訂正）が最初のフェンスに巻き戻る。
    """
    raw = '[draft]\n```json\n{"a": 0}\n```\n```json\n{"a": 1}\n```\n'
    parsed = P.parse(raw, {"format": "json", "extract": "fenced_or_whole"})
    assert parsed.json_value == {"a": 1}
    # 前置きが無くても同じ。main は全文から最初のフェンスを拾い直して ``{"a": 0}`` を返していた
    plain = '```json\n{"a": 0}\n```\n```json\n{"a": 1}\n```\n'
    assert P.parse(plain, {"format": "json", "extract": "fenced_or_whole"}).json_value == {"a": 1}
    # フェンスが無ければ、全文から従来どおり探す
    bare = P.parse('[draft] {"a": 2}', {"format": "json", "extract": "fenced_or_whole"})
    assert bare.json_value == {"a": 2}


def test_json_candidates_do_not_start_inside_a_string() -> None:
    """外側が通らなかったとき、**文字列の中の括弧**を次の候補にしない。

    末尾カンマで壊れた応答の ``"see [1, 2]"`` から ``[1, 2]`` を拾うと、形式不正が
    「形式は正しい」に化ける。
    """
    raw = '{"note": "see [1, 2]", "order_id": 4821,}'
    parsed = P.parse(raw, JSON_SPEC)
    assert parsed.format_ok is False
    assert parsed.payload == raw
    # 文字列より前に、通らない子の構造があっても同じ（親の文字列の状態を候補の間で保つ）
    nested = '{"bad": {x}, "note": "see [1, 2]",}'
    assert P.parse(nested, JSON_SPEC).format_ok is False
    # 前置きの引用符が閉じていなくても、最初の括弧は従来どおり見つける
    assert P.parse('5" pipe: {"a": 1}', JSON_SPEC).json_value == {"a": 1}

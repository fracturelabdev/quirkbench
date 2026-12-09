"""レポートのレンダリング（FLB-QB-001 §14）。

**表の形だけを見る。** 数値の正しさは `test_report_aggregate.py` が持つ。
ここで数値を検証すると、計算がレンダリング側にあることを許してしまう。
"""

from __future__ import annotations

from pathlib import Path

from quirkbench.cases import parse_case
from quirkbench.report.aggregate import aggregate
from quirkbench.report.render_compare import MAX_CHARS, pick_seed
from quirkbench.report.render_compare import render as render_compare
from quirkbench.report.render_profile import NA, UNTRUSTED_MARK
from quirkbench.report.render_profile import render as render_profile
from quirkbench.store import RunStore


def case_of(case_id, dim="instruct", lang="ja", pair=None, prompt="p"):
    raw = {
        "id": case_id,
        "dim": dim,
        "task": "t",
        "lang": lang,
        "prompt": prompt,
        "failure": {"format": "json"},
        "score": {"kind": "json_schema", "schema": {"type": "object"}},
    }
    if pair:
        raw["pair"] = pair
    case = parse_case(raw, Path(f"{case_id}.yaml"))
    return type(case)(
        **{
            **{f.name: getattr(case, f.name) for f in case.__dataclass_fields__.values()},
            "check_hash": "CH:" + case_id,
        }
    )


def build(tmp_path, rows, *, responses=None):
    store = RunStore(tmp_path, "r")
    store.dir.mkdir(parents=True, exist_ok=True)
    for index, (model, case_id, seed, score) in enumerate(rows):
        store.append_generation(
            {
                "gen_id": f"g{index}",
                "model": model,
                "model_digest": "d",
                "ollama_version": "0.32.13",
                "case_id": case_id,
                "seed": seed,
                "eval_count": 10,
                "eval_duration_ns": 100_000_000,
                "prompt_eval_count": 5,
                "prompt_eval_duration_ns": 10_000_000,
                "load_duration_ns": 1_000_000,
                "wall_seconds": 0.1,
                "done_reason": "stop",
                "response": (responses or {}).get((model, case_id), "本文"),
            }
        )
        store.append_score(
            {
                "gen_id": f"g{index}",
                "ts": "t",
                "scorer_version": 2,
                "check_hash": "CH:" + case_id,
                "score": score,
                "failure_tags": ["preamble"] if score == 0.0 else [],
                "failure_applicable": ["preamble", "wrong_language"],
            }
        )
    return store


# ------------------------------------------------------------ プロファイル


def test_untrusted_z_is_marked_not_removed(tmp_path) -> None:
    """**消すと情報が減る。** 1 ケースで決まっていることが読めればよい（§14.5）。"""
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    text = render_profile(aggregate(store, [case_of("c")]))
    assert f"σ{UNTRUSTED_MARK}" in text


def test_trusted_z_has_no_mark(tmp_path) -> None:
    store = build(
        tmp_path,
        [("a", "c1", 0, 0.0), ("b", "c1", 0, 1.0), ("a", "c2", 0, 0.1), ("b", "c2", 0, 0.9)],
    )
    text = render_profile(aggregate(store, [case_of("c1"), case_of("c2")]))
    assert f"σ{UNTRUSTED_MARK}" not in text


def test_uneven_section_lists_cases_in_name_order(tmp_path) -> None:
    store = build(
        tmp_path,
        [
            ("b-model", "z", 0, 1.0),
            ("a-model", "z", 0, 0.0),
            ("a-model", "z", 1, 0.0),
            ("a-model", "y", 0, 1.0),
            ("b-model", "y", 0, 0.0),
            ("a-model", "x", 0, 1.0),
        ],
    )
    text = render_profile(aggregate(store, [case_of("x"), case_of("y"), case_of("z")]))
    assert "## モデル間で件数が揃っていないケース" in text
    assert "件数は採点済みの生成の件数（0 は 1 件も無い）" in text
    assert "欠けたモデルはその分だけ有利・不利に見えうる" in text
    section = text.split("## モデル間で件数が揃っていないケース")[1]
    assert section.index("`x`") < section.index("`z`")
    assert "`y`" not in section


def test_uneven_section_is_omitted_when_counts_match(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    text = render_profile(aggregate(store, [case_of("c")]))
    assert "件数が揃っていない" not in text


def test_stale_generations_are_stated_at_the_top(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    store.append_generation(
        {
            "gen_id": "gx",
            "model": "a",
            "model_digest": "d",
            "ollama_version": "0.32.13",
            "case_id": "c",
            "prompt_hash": "OLD",
            "response": "x",
        }
    )
    text = render_profile(aggregate(store, [case_of("c")]))
    assert "現行のケース定義と合わない生成（プロンプトか options が変わった）: **1** 件" in text
    assert "現行の定義で作った生成が 1 件も無いケース" not in text


def test_stale_only_cases_are_named_at_the_top(tmp_path) -> None:
    """現行の生成が 1 件も無いケースは集計表から消える。冒頭で名指しする。"""
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    for gen_id in ("gx", "gy"):
        store.append_generation(
            {
                "gen_id": gen_id,
                "model": "a",
                "model_digest": "d",
                "ollama_version": "0.32.13",
                "case_id": "old-" + gen_id,
                "prompt_hash": "OLD",
                "response": "x",
            }
        )
    cases = [case_of("c"), case_of("old-gx"), case_of("old-gy")]
    text = render_profile(aggregate(store, cases))
    assert (
        "うち、現行の定義で作った生成が 1 件も無いケース: `old-gx`, `old-gy`（集計に出ていない）"
        in text
    )


def test_unmeasurable_dimension_says_so(tmp_path) -> None:
    """**「差が無い」ではなく「測れていない」**と書く（§14.4）。"""
    store = build(tmp_path, [("a", "c", 0, 1.0), ("b", "c", 0, 1.0)])
    text = render_profile(aggregate(store, [case_of("c")]))
    assert "測れていない" in text
    assert "z を出していない" in text


def test_excluded_cases_are_listed_with_a_reason(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 0, 1.0), ("b", "c", 0, 1.0)])
    text = render_profile(aggregate(store, [case_of("c")]))
    assert "集計から外したケース: 1 件" in text
    assert "ceiling" in text


def test_no_excluded_cases_says_so_explicitly(tmp_path) -> None:
    """**0 件と「見ていない」を区別する。**"""
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    text = render_profile(aggregate(store, [case_of("c")]))
    assert "集計から外したケースは無い" in text


def test_a_dimension_without_pairs_renders_na_not_zero(tmp_path) -> None:
    """**0 と書かない**（§14.7）。"""
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    text = render_profile(aggregate(store, [case_of("c")]))
    ja_section = text.split("## `ja_penalty`", 1)[1].split("## ", 1)[0]
    assert NA in ja_section
    assert "+0.000" not in ja_section


def test_candidate_tags_are_in_a_separate_table(tmp_path) -> None:
    """**主表に出すのは hard / declared だけ**（§6-C）。"""
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    text = render_profile(aggregate(store, [case_of("c")]))
    declared = text.split("### 宣言があれば固い", 1)[1].split("### ", 1)[0]
    candidate = text.split("### 候補（主表に出さない）", 1)[1]
    assert "`preamble`" in declared
    assert "`wrong_language`" not in declared
    assert "`wrong_language`" in candidate
    assert "人が行う" in candidate


def test_a_tier_with_no_tags_is_omitted(tmp_path) -> None:
    """**空の表を出さない。** 「0 件」と「その階層の型を一度も適用していない」は違う。"""
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    text = render_profile(aggregate(store, [case_of("c")]))
    assert "### 固い判定" not in text


def test_zero_denominator_renders_na(tmp_path) -> None:
    """**`0/0` を 0% と書かない**（§14.8）。"""
    store = RunStore(tmp_path, "r")
    store.dir.mkdir(parents=True, exist_ok=True)
    store.append_generation(
        {
            "gen_id": "g",
            "model": "a",
            "model_digest": "d",
            "ollama_version": "0.32.13",
            "case_id": "c",
            "seed": 0,
            "eval_count": 1,
            "eval_duration_ns": 1,
            "prompt_eval_count": 1,
            "prompt_eval_duration_ns": 1,
            "load_duration_ns": 0,
        }
    )
    store.append_score(
        {
            "gen_id": "g",
            "ts": "t",
            "scorer_version": 2,
            "check_hash": "CH:c",
            "score": 0.5,
            "failure_tags": ["truncated"],
            "failure_applicable": [],
        }
    )
    text = render_profile(aggregate(store, [case_of("c")]))
    assert f"| `truncated` | {NA} |" in text


def test_secondary_metric_is_labelled_untrustworthy(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    text = render_profile(aggregate(store, [case_of("c")]))
    section = text.split("## 副指標", 1)[1]
    assert "単体では信用できない" in section
    assert "上を採る" in section


# ------------------------------------------------------------ 比較ビュー


def _add_stale(store, case_id, *, seed, response):
    store.append_generation(
        {
            "gen_id": f"stale-{case_id}-{seed}",
            "model": "a",
            "model_digest": "d",
            "ollama_version": "0.32.13",
            "case_id": case_id,
            "seed": seed,
            "prompt_hash": "OLD",
            "response": response,
        }
    )


def test_compare_does_not_show_responses_to_an_old_prompt(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 5, 1.0)], responses={("a", "c"): "現行の応答"})
    _add_stale(store, "c", seed=5, response="旧プロンプトへの応答")
    text = render_compare(store, [case_of("c")], seed=5)
    assert "現行の応答" in text
    assert "旧プロンプトへの応答" not in text
    assert "旧プロンプトへの応答" not in render_compare(
        store, [case_of("c")], seed=None, all_seeds=True
    )


def test_pick_seed_ignores_seeds_only_stale_rows_have(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 7, 1.0)])
    _add_stale(store, "c", seed=1, response="x")
    assert pick_seed(store, [case_of("c")]) == 7


def test_pick_seed_ignores_rows_of_undefined_cases(tmp_path) -> None:
    """表示側は定義に無いケースの行を出さない。seed だけそこから選ぶと、比較ビューが空になる。"""
    store = build(tmp_path, [("a", "c", 7, 1.0), ("a", "gone", 1, 1.0)])
    assert pick_seed(store, [case_of("c")]) == 7


def test_compare_uses_the_lowest_seed(tmp_path) -> None:
    """**選択が結論を作らないようにする**（§14.10）。"""
    store = build(
        tmp_path,
        [("a", "c", 7, 0.0), ("a", "c", 3, 1.0)],
        responses={("a", "c"): "共通本文"},
    )
    assert pick_seed(store, [case_of("c")]) == 3
    text = render_compare(store, [case_of("c")], seed=3)
    assert "seed = 3" in text
    # **見出しだけを見ない。** 絞り込みが効いていないと 2 件とも出るが、
    # 見出しは同じなので気づけない（変異検査で実際に生き残った）
    assert text.count("### `a`") == 1


def test_compare_includes_every_model(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    text = render_compare(store, [case_of("c")], seed=0)
    assert "`a`" in text
    assert "`b`" in text


def test_compare_shows_the_prompt(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 0, 0.0)])
    text = render_compare(store, [case_of("c", prompt="固有のお題")], seed=0)
    assert "固有のお題" in text


def test_fences_in_the_output_do_not_break_the_view(tmp_path) -> None:
    """**生出力にはコードフェンスが普通に含まれる。**

    ``` で囲むと途中で閉じ、以降の表示が壊れたまま
    「モデルの出力が壊れている」ように見える。
    """
    body = "```python\nx = 1\n```"
    store = build(tmp_path, [("a", "c", 0, 1.0)], responses={("a", "c"): body})
    text = render_compare(store, [case_of("c")], seed=0)
    assert "````" in text
    assert body in text


def test_long_output_is_clipped_and_says_so(tmp_path) -> None:
    body = "あ" * (MAX_CHARS + 100)
    store = build(tmp_path, [("a", "c", 0, 1.0)], responses={("a", "c"): body})
    text = render_compare(store, [case_of("c")], seed=0)
    assert "先頭のみ" in text
    assert body not in text


def test_all_seeds_includes_every_repeat(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 0, 0.0), ("a", "c", 1, 1.0)])
    text = render_compare(store, [case_of("c")], seed=0, all_seeds=True)
    assert text.count("### `a`") == 2


def test_empty_response_is_shown_as_empty_not_blank(tmp_path) -> None:
    """空を空欄で出すと、生成が無かったのか空だったのか読めない。"""
    store = build(tmp_path, [("a", "c", 0, 0.0)], responses={("a", "c"): "   "})
    text = render_compare(store, [case_of("c")], seed=0)
    assert "(空)" in text


# ------------------------------ モデル名の短縮（§15.5b）


def test_names_are_shortened_within_one_family() -> None:
    from quirkbench.report.render_profile import short_names

    assert short_names(["qwen2.5:0.5b", "qwen2.5:7b"]) == {
        "qwen2.5:0.5b": "0.5b",
        "qwen2.5:7b": "7b",
    }


def test_a_collision_disables_shortening_for_everyone() -> None:
    """**別ファミリを足した瞬間に別モデルが同じ名前で並ぶ**（S6 で実際に起きた）。

    一部だけ短縮すると、どれが短縮されているのかを読み手が判断できない。
    """
    from quirkbench.report.render_profile import short_names

    models = ["qwen2.5:3b", "llama3.2:3b", "qwen2.5:7b"]
    assert short_names(models) == {m: m for m in models}


def test_latest_is_shortened_to_the_model_name() -> None:
    """``:latest`` はサイズを表すタグではない。``latest`` と書くと何のモデルか分からない（#27）。"""
    from quirkbench.report.render_profile import short_names

    assert short_names(["llama3.2:latest"]) == {"llama3.2:latest": "llama3.2"}
    assert short_names(["a:latest", "b:latest"]) == {"a:latest": "a", "b:latest": "b"}


def test_a_registry_port_is_not_taken_for_a_tag() -> None:
    """タグは最後の ``/`` より後ろの ``:`` の後ろだけ（``has_tag`` と同じ規則）。

    ``host:5000/name:3b`` を最初の ``:`` で切ると ``5000/name:3b`` になる。
    """
    from quirkbench.report.render_profile import short_names

    assert short_names(["host:5000/name:3b", "host:5000/name:7b"]) == {
        "host:5000/name:3b": "3b",
        "host:5000/name:7b": "7b",
    }


def test_a_port_without_a_tag_is_not_shortened() -> None:
    from quirkbench.report.render_profile import short_names

    assert short_names(["host:5000/name"]) == {"host:5000/name": "host:5000/name"}
    models = ["host:5000/name", "host:5000/name:3b"]
    assert short_names(models) == {"host:5000/name": "host:5000/name", "host:5000/name:3b": "3b"}


def test_latest_with_a_port_drops_only_the_tag() -> None:
    from quirkbench.report.render_profile import short_names

    assert short_names(["host:5000/name:latest"]) == {"host:5000/name:latest": "host:5000/name"}


def test_latest_mixed_with_size_tags_is_not_shortened() -> None:
    """``llama3.2`` と ``3b`` を並べると、``3b`` が llama3.2 の別サイズだと読めない。

    サイズのタグへの短縮は 1 ファミリのときだけ通用する。モデル名への短縮と混ざったら
    どちらの読み方か判断できないので、全部を元の名前で出す。
    """
    from quirkbench.report.render_profile import short_names

    for models in (["llama3.2:latest", "qwen2.5:7b"], ["llama3.2:latest", "llama3.2:3b"]):
        assert short_names(models) == {m: m for m in models}


def test_the_report_never_shows_two_models_under_one_name(tmp_path) -> None:
    store = build(
        tmp_path,
        [("qwen2.5:3b", "c", 0, 0.0), ("llama3.2:3b", "c", 0, 1.0)],
    )
    text = render_profile(aggregate(store, [case_of("c")]))
    assert "`qwen2.5:3b`" in text
    assert "`llama3.2:3b`" in text


# ------------------------------------------------------------ 脱線ゲートの表
#
# **落とした件数を出さないと、削られたことに誰も気づけない**（§17.11）。


def _agg_with_gate(gate):
    """`Aggregation` を直に組む。ここは表の形だけを見るので store を通さない。"""
    from quirkbench.report.aggregate import Aggregation, CaseStat

    agg = Aggregation(run_id="r", models=["m-a", "m-b"])
    agg.cases.append(
        CaseStat(
            case_id="ideate-x-ja",
            dim="ideate",
            lang="ja",
            by_model={"m-a": 0.2, "m-b": 0.1},
            sd_by_model={"m-a": 0.0, "m-b": 0.0},
            n_by_model={"m-a": 1, "m-b": 1},
            discriminating=True,
            degenerate_kind=None,
            gate_drop_by_model=gate,
        )
    )
    return agg


def _gate_row(text: str) -> str:
    """**ゲートの節に絞ってから探す。** ケース単位の表にも同じ行頭があるので、
    文書全体から `next()` で拾うと別の表を掴む（実際に掴んだ）。"""
    section = text.split("## 脱線ゲートが落とした割合", 1)[1].split("\n## ", 1)[0]
    return next(ln for ln in section.splitlines() if ln.startswith("| `ideate-x-ja`"))


def test_the_gate_table_shows_the_drop_rate() -> None:
    text = render_profile(_agg_with_gate({"m-a": 0.48, "m-b": 0.0}))
    assert "## 脱線ゲートが落とした割合" in text
    row = _gate_row(text)
    assert "0.480" in row
    assert "0.000" in row


def test_a_run_without_any_gate_has_no_gate_table() -> None:
    """**節ごと出さない。** 空の表を出すと「測ったが 0 だった」に読める。"""
    text = render_profile(_agg_with_gate({}))
    assert "## 脱線ゲートが落とした割合" not in text


def test_a_model_missing_from_the_gate_is_not_written_as_zero() -> None:
    """**0 と書かない。** 0 は「落ちなかった」で、「測っていない」とは違う。"""
    text = render_profile(_agg_with_gate({"m-a": 0.48}))
    assert NA in _gate_row(text)


# ------------------------------------------------- `diversity` の崖の表（§19.8）


def _agg_with_floor(floor):
    from quirkbench.report.aggregate import Aggregation, CaseStat

    agg = Aggregation(run_id="r", models=["m-a", "m-b"])
    agg.cases.append(
        CaseStat(
            case_id="ideate-x-ja",
            dim="ideate",
            lang="ja",
            by_model={"m-a": 0.2, "m-b": 0.0},
            sd_by_model={"m-a": 0.0, "m-b": 0.0},
            n_by_model={"m-a": 1, "m-b": 1},
            discriminating=True,
            degenerate_kind=None,
            floor_rate_by_model=floor,
        )
    )
    return agg


def test_崖の割合が表に出る() -> None:
    """**黙って 0 になった生成を数えられなければ、後から寄与を切り分けられない。**"""
    text = render_profile(_agg_with_floor({"m-a": 0.0, "m-b": 0.6}))
    section = text.split("## `diversity` の崖に落ちた割合", 1)[1]
    row = next(ln for ln in section.splitlines() if ln.startswith("| `ideate-x-ja`"))
    assert "0.000" in row
    assert "0.600" in row


def test_崖の無い次元では表ごと出さない() -> None:
    """**0 と書くと「落ちなかった」に読める。** ゲートの表と同じ規則。"""
    assert "崖に落ちた割合" not in render_profile(_agg_with_floor({}))

"""レポートの集計（FLB-QB-001 §14）。

**残差と σ の計算はここだけで検証する。** レンダリング側は表の形を見る。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quirkbench.cases import parse_case
from quirkbench.report.aggregate import (
    SAME_SCORE_EPSILON,
    InconsistentRun,
    aggregate,
)
from quirkbench.store import RunStore

SCHEMA = {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}


def make_case(case_id: str, dim: str = "instruct", lang: str = "ja", pair: str | None = None):
    raw = {
        "id": case_id,
        "dim": dim,
        "task": "t",
        "lang": lang,
        "prompt": "p",
        "failure": {"format": "json"},
        "score": {"kind": "json_schema", "schema": SCHEMA},
    }
    if pair:
        raw["pair"] = pair
    return parse_case(raw, Path(f"{case_id}.yaml"))


def build(tmp_path, rows, *, run="r", version="0.32.13", digests=None):
    """``rows`` は ``(model, case_id, seed, score)``。生成と採点を両方書く。"""
    store = RunStore(tmp_path, run)
    store.dir.mkdir(parents=True, exist_ok=True)
    for index, (model, case_id, seed, score) in enumerate(rows):
        gen_id = f"g{index}"
        store.append_generation(
            {
                "gen_id": gen_id,
                "model": model,
                "model_digest": (digests or {}).get((model, index), f"digest-{model}"),
                "ollama_version": version,
                "case_id": case_id,
                "seed": seed,
                "eval_count": 10,
                "eval_duration_ns": 100_000_000,
                "prompt_eval_count": 5,
                "prompt_eval_duration_ns": 10_000_000,
                "load_duration_ns": 50_000_000,
                "response": "x",
            }
        )
        store.append_score(
            {
                "gen_id": gen_id,
                "ts": f"2026-08-25T00:00:{index:02d}+00:00",
                "scorer_version": 2,
                "check_hash": "CH:" + case_id,
                "score": score,
                "sub_metrics": {},
                "failure_tags": [],
                "failure_applicable": [],
            }
        )
    return store


def cases_for(ids, **kw):
    out = []
    for case_id in ids:
        case = make_case(case_id, **kw.get(case_id, {}))
        out.append(
            type(case)(
                **{
                    **{f.name: getattr(case, f.name) for f in case.__dataclass_fields__.values()},
                    "check_hash": "CH:" + case_id,
                }
            )
        )
    return out


# ------------------------------------------------------------ 読み出し規則


def test_takes_the_highest_scorer_version(tmp_path) -> None:
    store = build(tmp_path, [("m", "c", 0, 0.0)])
    store.append_score(
        {
            "gen_id": "g0",
            "ts": "2026-08-25T00:00:00+00:00",
            "scorer_version": 3,
            "check_hash": "CH:c",
            "score": 1.0,
            "failure_tags": [],
            "failure_applicable": [],
        }
    )
    agg = aggregate(store, cases_for(["c"]))
    assert agg.cases[0].by_model["m"] == 1.0


def test_ties_on_version_are_broken_by_ts(tmp_path) -> None:
    """**期待値を直すと同一 version で `check_hash` 違いの行ができる**（§9）。"""
    store = build(tmp_path, [("m", "c", 0, 0.0)])
    store.append_score(
        {
            "gen_id": "g0",
            "ts": "2026-08-25T09:00:00+00:00",
            "scorer_version": 2,
            "check_hash": "CH:c",
            "score": 1.0,
            "failure_tags": [],
            "failure_applicable": [],
        }
    )
    agg = aggregate(store, cases_for(["c"]))
    assert agg.cases[0].by_model["m"] == 1.0


def test_rows_with_a_stale_check_hash_are_ignored(tmp_path) -> None:
    store = build(tmp_path, [("m", "c", 0, 1.0)])
    store.append_score(
        {
            "gen_id": "g0",
            "ts": "2026-08-25T09:00:00+00:00",
            "scorer_version": 9,
            "check_hash": "OLD",
            "score": 0.0,
            "failure_tags": [],
            "failure_applicable": [],
        }
    )
    agg = aggregate(store, cases_for(["c"]))
    assert agg.cases[0].by_model["m"] == 1.0


def test_unscored_generations_are_counted_not_dropped(tmp_path) -> None:
    """**黙って落とすと、採点し直し忘れに気づけない**（§14.2）。"""
    store = build(tmp_path, [("m", "c", 0, 1.0)])
    store.append_generation(
        {
            "gen_id": "orphan",
            "model": "m",
            "model_digest": "digest-m",
            "ollama_version": "0.32.13",
            "case_id": "c",
            "seed": 0,
        }
    )
    agg = aggregate(store, cases_for(["c"]))
    assert agg.unscored == 1


# ------------------------------------------------------ 測定条件のずれ


def test_digest_drift_within_a_run_is_rejected(tmp_path) -> None:
    """**差し引かれるのが難易度でなくなる**（§14.1）。"""
    store = build(tmp_path, [("m", "c", 0, 1.0)])
    store.append_generation(
        {
            "gen_id": "x",
            "model": "m",
            "model_digest": "DIFFERENT",
            "ollama_version": "0.32.13",
            "case_id": "c",
            "seed": 1,
        }
    )
    with pytest.raises(InconsistentRun, match="モデルの中身が変わっている"):
        aggregate(store, cases_for(["c"]))


def test_mixed_ollama_versions_are_rejected(tmp_path) -> None:
    store = build(tmp_path, [("m", "c", 0, 1.0)])
    store.append_generation(
        {
            "gen_id": "x",
            "model": "m",
            "model_digest": "digest-m",
            "ollama_version": "9.9.9",
            "case_id": "c",
            "seed": 1,
        }
    )
    with pytest.raises(InconsistentRun, match="ollama のバージョン"):
        aggregate(store, cases_for(["c"]))


# --------------------------------------------------------- 識別力の判定


def test_all_models_at_ceiling_is_excluded(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 0, 1.0), ("b", "c", 0, 1.0)])
    agg = aggregate(store, cases_for(["c"]))
    assert agg.cases[0].discriminating is False
    assert agg.cases[0].degenerate_kind == "ceiling"


def test_all_models_at_floor_is_reported_separately(tmp_path) -> None:
    """**同じ「除外」でも次の手が違う**（§14.3）。緩いのか、難しすぎるのか。"""
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 0.0)])
    agg = aggregate(store, cases_for(["c"]))
    assert agg.cases[0].degenerate_kind == "floor"


def test_all_models_equal_but_mid_is_flat(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 0, 0.5), ("b", "c", 0, 0.5)])
    agg = aggregate(store, cases_for(["c"]))
    assert agg.cases[0].degenerate_kind == "flat"


def test_a_difference_below_epsilon_is_not_discriminating(tmp_path) -> None:
    """**厳密比較にすると浮動小数の最下位ビットで識別力ありと誤判定する**（§14.3）。"""
    store = build(tmp_path, [("a", "c", 0, 0.5), ("b", "c", 0, 0.5 + SAME_SCORE_EPSILON / 10)])
    agg = aggregate(store, cases_for(["c"]))
    assert agg.cases[0].discriminating is False


def test_a_real_difference_is_discriminating(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 0, 0.5), ("b", "c", 0, 0.6)])
    agg = aggregate(store, cases_for(["c"]))
    assert agg.cases[0].discriminating is True


# ---------------------------------------------------------- 残差と σ


def test_residual_cancels_case_difficulty(tmp_path) -> None:
    """全モデルが落とすケースは、全員の残差が 0 付近になる（§3）。"""
    store = build(
        tmp_path,
        [
            ("a", "hard", 0, 0.1),
            ("b", "hard", 0, 0.1 + 1e-3),
            ("a", "easy", 0, 0.9),
            ("b", "easy", 0, 0.9 + 1e-3),
        ],
    )
    agg = aggregate(store, cases_for(["hard", "easy"]))
    dim = agg.dims[0]
    assert dim.residual_by_model["a"] == pytest.approx(-5e-4)
    assert dim.residual_by_model["b"] == pytest.approx(5e-4)


def test_non_discriminating_cases_do_not_enter_the_residual(tmp_path) -> None:
    store = build(
        tmp_path,
        [
            ("a", "flat", 0, 1.0),
            ("b", "flat", 0, 1.0),
            ("a", "real", 0, 0.0),
            ("b", "real", 0, 1.0),
        ],
    )
    agg = aggregate(store, cases_for(["flat", "real"]))
    dim = agg.dims[0]
    assert dim.discriminating_cases == 1
    assert dim.excluded_cases == 1
    assert dim.residual_by_model["a"] == pytest.approx(-0.5)


def test_absolute_keeps_every_case(tmp_path) -> None:
    """**「全モデルが満点だった」もモデルの事実**なので絶対値からは外さない。"""
    store = build(
        tmp_path,
        [
            ("a", "flat", 0, 1.0),
            ("b", "flat", 0, 1.0),
            ("a", "real", 0, 0.0),
            ("b", "real", 0, 1.0),
        ],
    )
    agg = aggregate(store, cases_for(["flat", "real"]))
    assert agg.dims[0].absolute_by_model["a"] == pytest.approx(0.5)


def test_zero_sigma_yields_no_z_rather_than_zero(tmp_path) -> None:
    """**0 を返すと「差が無い」と読める**が、実際は「測れていない」（§14.4）。"""
    store = build(tmp_path, [("a", "c", 0, 1.0), ("b", "c", 0, 1.0)])
    agg = aggregate(store, cases_for(["c"]))
    dim = agg.dims[0]
    assert dim.sd == 0.0
    assert dim.z_by_model == {}
    assert dim.measurable is False


def test_z_is_marked_untrusted_with_one_case(tmp_path) -> None:
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    assert aggregate(store, cases_for(["c"])).dims[0].z_is_trusted is False


def test_z_is_trusted_with_two_cases(tmp_path) -> None:
    store = build(
        tmp_path,
        [("a", "c1", 0, 0.0), ("b", "c1", 0, 1.0), ("a", "c2", 0, 0.2), ("b", "c2", 0, 0.9)],
    )
    assert aggregate(store, cases_for(["c1", "c2"])).dims[0].z_is_trusted is True


def test_sigma_is_population_not_sample(tmp_path) -> None:
    """標本推定にすると n が小さいとき σ が膨らみ、**z が縮んで「差が無い」方向に誤る**。

    §14.4 の判断。母集団標準偏差を使うことを値で固定する。
    """
    store = build(tmp_path, [("a", "c", 0, 0.0), ("b", "c", 0, 1.0)])
    dim = aggregate(store, cases_for(["c"])).dims[0]
    # 残差は ±0.5。母集団 sd = 0.5、標本 sd = 0.7071
    assert dim.sd == pytest.approx(0.5)
    assert dim.z_by_model["b"] == pytest.approx(1.0)


# ------------------------------------------------------- 反復ばらつき


def test_spread_separates_stable_from_lucky(tmp_path) -> None:
    """**「安定して弱い」と「たまに当たる」を分ける**（§14.6）。"""
    store = build(
        tmp_path,
        [
            ("stable", "c", 0, 0.0),
            ("stable", "c", 1, 0.0),
            ("lucky", "c", 0, 0.0),
            ("lucky", "c", 1, 1.0),
        ],
    )
    dim = aggregate(store, cases_for(["c"])).dims[0]
    assert dim.spread_by_model["stable"] == 0.0
    assert dim.spread_by_model["lucky"] == pytest.approx(0.5)
    # 平均スコアは違うが、どちらも「弱い」側にいる
    assert dim.absolute_by_model["stable"] == 0.0


# ---------------------------------------------------------- ja_penalty


def test_ja_penalty_needs_both_sides(tmp_path) -> None:
    store = build(tmp_path, [("m", "c-ja", 0, 0.0), ("m", "c-en", 0, 1.0)])
    cases = [
        make_case("c-ja", lang="ja", pair="c-en"),
        make_case("c-en", lang="en", pair="c-ja"),
    ]
    cases = [
        type(c)(
            **{
                **{f.name: getattr(c, f.name) for f in c.__dataclass_fields__.values()},
                "check_hash": "CH:" + c.id,
            }
        )
        for c in cases
    ]
    dim = aggregate(store, cases).dims[0]
    assert dim.ja_pairs == 1
    # **符号は en − ja**（§4・§15.3）。ja=0.0 / en=1.0 なので penalty は +1.0。
    # 「penalty」は正の値が罰であるべきで、逆にすると読み手が毎回符号を反転させる
    assert dim.ja_penalty_by_model["m"] == pytest.approx(+1.0)


def test_a_dimension_without_pairs_has_no_penalty_not_zero(tmp_path) -> None:
    """**0 は「差が無い」であって「測っていない」ではない**（§14.7）。"""
    store = build(tmp_path, [("m", "c", 0, 0.5)])
    dim = aggregate(store, cases_for(["c"])).dims[0]
    assert dim.ja_pairs == 0
    assert dim.ja_penalty_by_model == {}


def test_a_pair_missing_from_the_run_is_skipped(tmp_path) -> None:
    store = build(tmp_path, [("m", "c-ja", 0, 0.0)])
    case = make_case("c-ja", lang="ja", pair="c-en")
    case = type(case)(
        **{
            **{f.name: getattr(case, f.name) for f in case.__dataclass_fields__.values()},
            "check_hash": "CH:c-ja",
        }
    )
    dim = aggregate(store, [case]).dims[0]
    assert dim.ja_pairs == 0
    assert dim.ja_penalty_by_model == {}


# --------------------------------------------------------------- 性能


def test_throughput_is_summed_not_averaged(tmp_path) -> None:
    """**行ごとに tok/s を出してから平均すると「短い応答の速さ」を測る**（§14.9）。"""
    store = RunStore(tmp_path, "r")
    store.dir.mkdir(parents=True, exist_ok=True)
    # **数値を非対称にする。** (1, 1s) と (99, 1s) だと総和も行ごと平均も 50 になり、
    # 変異検査で「行ごとに平均する」が生き残る（実際に生き残った）
    for index, (count, ns) in enumerate([(10, 1_000_000_000), (10, 9_000_000_000)]):
        store.append_generation(
            {
                "gen_id": f"g{index}",
                "model": "m",
                "model_digest": "d",
                "ollama_version": "0.32.13",
                "case_id": "c",
                "seed": index,
                "eval_count": count,
                "eval_duration_ns": ns,
                "prompt_eval_count": 1,
                "prompt_eval_duration_ns": 1_000_000_000,
                "load_duration_ns": 0,
            }
        )
        store.append_score(
            {
                "gen_id": f"g{index}",
                "ts": "t",
                "scorer_version": 2,
                "check_hash": "CH:c",
                "score": 1.0,
                "failure_tags": [],
                "failure_applicable": [],
            }
        )
    perf = aggregate(store, cases_for(["c"])).perf[0]
    # 総和: 20 トークン / 10 秒 = 2.0
    # 行ごとの平均なら (10.0 + 1.111) / 2 = 5.56 になる
    assert perf.tokens_per_second == pytest.approx(2.0)
    assert perf.tokens_per_second != pytest.approx(5.56, abs=0.01)


def test_load_uses_median_not_mean(tmp_path) -> None:
    """**run の最初の 1 件だけモデルのロードが入る**（§14.9）。"""
    store = RunStore(tmp_path, "r")
    store.dir.mkdir(parents=True, exist_ok=True)
    for index, load in enumerate([5_000_000_000, 1_000_000, 1_000_000]):
        store.append_generation(
            {
                "gen_id": f"g{index}",
                "model": "m",
                "model_digest": "d",
                "ollama_version": "0.32.13",
                "case_id": "c",
                "seed": index,
                "eval_count": 1,
                "eval_duration_ns": 1_000_000_000,
                "prompt_eval_count": 1,
                "prompt_eval_duration_ns": 1_000_000,
                "load_duration_ns": load,
            }
        )
        store.append_score(
            {
                "gen_id": f"g{index}",
                "ts": "t",
                "scorer_version": 2,
                "check_hash": "CH:c",
                "score": 1.0,
                "failure_tags": [],
                "failure_applicable": [],
            }
        )
    perf = aggregate(store, cases_for(["c"])).perf[0]
    assert perf.load_ms_median == pytest.approx(1.0)


# ---------------------------------------------------------- 失敗型


def test_failure_denominator_is_applicable_not_total(tmp_path) -> None:
    """**宣言の無い型は母数に入らない**（§6-B・§14.8）。"""
    store = RunStore(tmp_path, "r")
    store.dir.mkdir(parents=True, exist_ok=True)
    for index, (tags, applicable) in enumerate(
        [(["preamble"], ["preamble", "format_broken"]), ([], [])]
    ):
        store.append_generation(
            {
                "gen_id": f"g{index}",
                "model": "m",
                "model_digest": "d",
                "ollama_version": "0.32.13",
                "case_id": "c",
                "seed": index,
                "eval_count": 1,
                "eval_duration_ns": 1,
                "prompt_eval_count": 1,
                "prompt_eval_duration_ns": 1,
                "load_duration_ns": 0,
            }
        )
        store.append_score(
            {
                "gen_id": f"g{index}",
                "ts": "t",
                "scorer_version": 2,
                "check_hash": "CH:c",
                "score": 1.0,
                "failure_tags": tags,
                "failure_applicable": applicable,
            }
        )
    counts = aggregate(store, cases_for(["c"])).failure_counts
    assert counts["preamble"]["m"] == (1, 1)
    assert counts["format_broken"]["m"] == (0, 1)


def test_json_round_trip_of_a_run(tmp_path) -> None:
    """store に書いた行がそのまま読み直せる（集計の前提）。"""
    store = build(tmp_path, [("m", "c", 0, 0.25)])
    rows = [json.loads(line) for line in (store.dir / "scores.jsonl").read_text().splitlines()]
    assert rows[0]["score"] == 0.25


# ------------------------------------------------------------ 脱線ゲートの寄与
#
# **`offtopic_rate` は S4 から書かれていたのに、読み返すものが 1 つも無かった。**
# 「黙って落とした件数は必ず出す」を、ここだけ守れていなかった（§17.11）。


def _with_gate(tmp_path, rows):
    """``rows`` は ``(model, case_id, score, offtopic_rate | None)``。"""
    store = RunStore(tmp_path, "g")
    store.dir.mkdir(parents=True, exist_ok=True)
    for index, (model, case_id, score, rate) in enumerate(rows):
        store.append_generation(
            {
                "gen_id": f"g{index}",
                "model": model,
                "model_digest": f"d-{model}",
                "ollama_version": "0.32.13",
                "case_id": case_id,
                "seed": 1000,
                "eval_count": 10,
                "eval_duration_ns": 10**8,
                "prompt_eval_count": 5,
                "prompt_eval_duration_ns": 10**7,
                "load_duration_ns": 10**6,
                "response": "x",
            }
        )
        store.append_score(
            {
                "gen_id": f"g{index}",
                "ts": f"2026-08-27T00:00:{index:02d}+00:00",
                "scorer_version": 2,
                "check_hash": "CH:" + case_id,
                "score": score,
                "sub_metrics": {} if rate is None else {"offtopic_rate": rate},
                "failure_tags": [],
                "failure_applicable": [],
            }
        )
    return store


def test_gate_drop_is_read_from_sub_metrics(tmp_path) -> None:
    store = _with_gate(tmp_path, [("m", "c", 1.0, 0.4), ("n", "c", 0.0, 0.0)])
    agg = aggregate(store, cases_for(["c"]))
    stat = agg.cases[0]
    assert stat.gate_drop_by_model == {"m": 0.4, "n": 0.0}


def test_gate_drop_is_the_mean_over_repeats(tmp_path) -> None:
    store = _with_gate(tmp_path, [("m", "c", 1.0, 0.2), ("m", "c", 1.0, 0.6)])
    agg = aggregate(store, cases_for(["c"]))
    assert agg.cases[0].gate_drop_by_model["m"] == 0.4


def test_a_case_without_a_gate_holds_nothing(tmp_path) -> None:
    """**0 と書かない。** 0 は「落ちなかった」で、「ゲートが無い」とは違う。"""
    store = _with_gate(tmp_path, [("m", "c", 1.0, None), ("n", "c", 0.0, None)])
    agg = aggregate(store, cases_for(["c"]))
    assert agg.cases[0].gate_drop_by_model == {}


# ------------------------------------------------- 現行ケース定義と合わない生成（stale）


def _write_hashed(tmp_path, rows, cases):
    """``rows`` は ``(model, case_id, score, extra)``。extra で生成行のハッシュを上書きする。"""
    by_id = {c.id: c for c in cases}
    store = RunStore(tmp_path, "r")
    store.dir.mkdir(parents=True, exist_ok=True)
    for index, (model, case_id, score, extra) in enumerate(rows):
        case = by_id[case_id]
        gen = {
            "gen_id": f"g{index}",
            "model": model,
            "model_digest": f"digest-{model}",
            "ollama_version": "0.32.13",
            "case_id": case_id,
            "seed": index,
            "eval_count": 10,
            "eval_duration_ns": 100_000_000,
            "response": "x",
            "prompt_hash": case.prompt_hash,
            "options_hash": case.options_hash,
        }
        gen.update(extra)
        store.append_generation(gen)
        store.append_score(
            {
                "gen_id": f"g{index}",
                "ts": f"2026-08-25T00:00:{index:02d}+00:00",
                "scorer_version": 2,
                "check_hash": case.check_hash,
                "score": score,
                "sub_metrics": {},
                "failure_tags": [],
                "failure_applicable": [],
            }
        )
    return store


@pytest.mark.parametrize("field", ["prompt_hash", "options_hash"])
def test_generation_with_stale_hash_is_excluded_and_counted(tmp_path, field) -> None:
    cases = cases_for(["a"])
    store = _write_hashed(tmp_path, [("m1", "a", 1.0, {}), ("m1", "a", 0.0, {field: "OLD"})], cases)
    agg = aggregate(store, cases)
    assert agg.stale == 1
    assert agg.unscored == 0
    assert agg.cases[0].by_model["m1"] == 1.0
    assert agg.cases[0].n_by_model["m1"] == 1


def test_generation_without_hash_fields_is_kept(tmp_path) -> None:
    """手作りデータ（CI・既存テスト）はハッシュを持たない。本物の runner は必ず書く。"""
    cases = cases_for(["a"])
    store = build(tmp_path, [("m1", "a", 1, 1.0), ("m1", "a", 2, 0.0)])
    agg = aggregate(store, cases)
    assert agg.stale == 0
    assert agg.cases[0].n_by_model["m1"] == 2


def test_perf_ignores_stale_generations(tmp_path) -> None:
    cases = cases_for(["a"])
    store = _write_hashed(
        tmp_path,
        [("m1", "a", 1.0, {}), ("m1", "a", 0.0, {"prompt_hash": "OLD", "eval_count": 1000})],
        cases,
    )
    agg = aggregate(store, cases)
    assert agg.perf[0].tokens_per_second == pytest.approx(10 / 0.1)


def test_rows_of_cases_outside_the_subset_are_not_stale(tmp_path) -> None:
    """stability はケースの部分集合で呼ぶ。`by_id` に無いケースは stale に数えない。"""
    cases = cases_for(["a", "b"])
    store = _write_hashed(
        tmp_path, [("m1", "a", 1.0, {}), ("m1", "b", 1.0, {"prompt_hash": "X"})], cases
    )
    agg = aggregate(store, cases[:1])
    assert agg.stale == 0


def test_stale_only_names_cases_without_a_current_generation(tmp_path) -> None:
    """stale と現行が揃うケースは入れない。stale 行だけのケースを id 順で入れる。"""
    cases = cases_for(["a", "b", "c"])
    store = _write_hashed(
        tmp_path,
        [
            ("m1", "a", 1.0, {}),
            ("m1", "a", 0.0, {"prompt_hash": "OLD"}),
            ("m1", "c", 1.0, {"options_hash": "OLD"}),
            ("m1", "b", 1.0, {"prompt_hash": "OLD"}),
        ],
        cases,
    )
    agg = aggregate(store, cases)
    assert agg.stale == 3
    assert agg.stale_only == ["b", "c"]


def test_stale_only_names_a_case_whose_only_rows_are_stale_failures(tmp_path) -> None:
    """古い定義での失敗行しか無いケースも名指しする。

    失敗行は stale なので「回復していない失敗」に数えず、成功行が無いので表にも出ない。
    ここで拾わないと、プロンプトを変えたケースがどこにも現れずに消える。
    現行の成功があるケースと、定義に無いケースは入れない。
    """
    cases = cases_for(["a", "b"])
    store = _write_hashed(tmp_path, [("m1", "a", 1.0, {})], cases)
    store.append_generation(_error_row("e-b", cases[1], prompt_hash="OLD"))
    store.append_generation(_error_row("e-a", cases[0], prompt_hash="OLD"))
    store.append_generation({**_error_row("e-x", cases[1], prompt_hash="OLD"), "case_id": "gone"})
    agg = aggregate(store, cases)
    assert agg.stale_only == ["b"]
    assert agg.unrecovered_errors == 0


def test_stale_only_models_names_a_model_whose_only_rows_are_stale_failures(tmp_path) -> None:
    """古い定義での失敗行しか無いモデルも名指しする（ケース側と同じ理由）。

    ケース側は、別のモデルの現行の成功があると消える。モデル側で拾わないと列ごと消える。
    直近の実行が対象から外したモデルは名指ししない。
    """
    cases = cases_for(["a"])
    store = _write_hashed(tmp_path, [("m1", "a", 1.0, {})], cases)
    store.append_generation(_error_row("e1", cases[0], model="m1", prompt_hash="OLD"))
    store.append_generation(_error_row("e2", cases[0], model="m2", prompt_hash="OLD"))
    store.append_generation({**_error_row("e3", cases[0], model="m3"), "case_id": "gone"})
    agg = aggregate(store, cases)
    assert agg.stale_only == []
    assert agg.stale_only_models == ["m2"]
    store.write_meta({"models": {"m1": {}}})
    assert aggregate(store, cases).stale_only_models == []


def test_stale_only_is_counted_within_the_given_cases(tmp_path) -> None:
    cases = cases_for(["a", "b"])
    store = _write_hashed(
        tmp_path, [("m1", "a", 1.0, {}), ("m1", "b", 1.0, {"prompt_hash": "OLD"})], cases
    )
    assert aggregate(store, cases[:1]).stale_only == []


def test_rows_of_undefined_cases_are_set_aside_not_unscored(tmp_path) -> None:
    """定義に無いケースの行は、未採点にも整合検査にも入れず、別に数える。

    ケースを消したり改名したりした run では、その行は追記専用の jsonl から消えない。
    未採点に数えると `qb report` が永久に失敗し、整合検査に入れると、消したケースの
    古い行（別の ollama_version）だけで集計ごと止まる。stability の部分集合も同じ形になる。
    """
    cases = cases_for(["a", "b"])
    store = _write_hashed(
        tmp_path,
        [
            ("m1", "a", 1.0, {}),
            ("m1", "b", 1.0, {}),
            ("m2", "b", 0.0, {"options_hash": "OLD", "ollama_version": "0.30.0"}),
        ],
        cases,
    )
    full = aggregate(store, cases)
    assert (full.stale, full.undefined) == (1, 0)
    subset = aggregate(store, cases[:1])
    assert subset.models == ["m1"]
    assert (subset.undefined, subset.unscored, subset.stale) == (2, 0, 0)


def test_models_with_only_stale_rows_are_named(tmp_path) -> None:
    """一部のモデルだけ作り直すと、残りのモデルは列ごと消える。件数の不揃いにも出ない。"""
    cases = cases_for(["a"])
    store = _write_hashed(
        tmp_path,
        [("m1", "a", 1.0, {}), ("m2", "a", 0.0, {"prompt_hash": "OLD"})],
        cases,
    )
    agg = aggregate(store, cases)
    assert agg.models == ["m1"]
    assert agg.uneven == []
    assert agg.stale_only == []
    assert agg.stale_only_models == ["m2"]
    # 直近の `qb run` が m2 を対象から外していれば、名指ししない（外したモデルで永久に失敗しない）
    store.write_meta({"models": {"m1": {}}})
    assert aggregate(store, cases).stale_only_models == []
    store.write_meta({"models": {"m1": {}, "m2": {}}})
    assert aggregate(store, cases).stale_only_models == ["m2"]


def test_unrecovered_errors_skip_failures_of_a_replaced_digest(tmp_path) -> None:
    """モデルを更新して作り直した組は、旧 digest での失敗を数えない（完了キーに digest が入る）。

    **作り直しが済んでいない組の失敗は数える。** digest が違うだけで捨てると、更新後の
    実行が途中で止まったとき、まだ生成していない分の失敗が消えて終了コード 0 になる。
    """
    cases = cases_for(["a"])
    case = cases[0]
    store = _write_hashed(tmp_path, [("m1", "a", 1.0, {"seed": 1, "attempt": 0})], cases)
    store.append_generation(_error_row("old", case, seed=1, model_digest="digest-before-update"))
    assert aggregate(store, cases).unrecovered_errors == 1
    store.write_meta({"models": {"m1": {}}, "model_digests": {"m1": "digest-m1"}})
    assert aggregate(store, cases).unrecovered_errors == 0
    # 現在の digest での失敗は数える
    store.append_generation(_error_row("now", case, seed=2))
    assert aggregate(store, cases).unrecovered_errors == 1
    # 同じ組の旧 digest での失敗が重なっても 1 件
    store.append_generation(_error_row("old2", case, seed=2, model_digest="digest-before-update"))
    assert aggregate(store, cases).unrecovered_errors == 1
    # 現行の digest でまだ成功していない組の、旧 digest での失敗は数える
    store.append_generation(_error_row("old3", case, seed=3, model_digest="digest-before-update"))
    assert aggregate(store, cases).unrecovered_errors == 2


# ------------------------------------------------- 回復していない生成失敗


def _error_row(gen_id, case, model="m1", seed=0, **extra):
    return {
        "gen_id": gen_id,
        "model": model,
        "model_digest": f"digest-{model}",
        "case_id": case.id,
        "prompt_hash": case.prompt_hash,
        "options_hash": case.options_hash,
        "seed": seed,
        "attempt": 0,
        "error": "timeout",
        **extra,
    }


def test_unrecovered_errors_count_keys_without_a_success(tmp_path) -> None:
    cases = cases_for(["a"])
    case = cases[0]
    store = _write_hashed(tmp_path, [("m1", "a", 1.0, {"seed": 1, "attempt": 0})], cases)
    # seed 1 は同じキーの成功行がある。seed 2 は 2 回失敗しても 1 件
    store.append_generation(_error_row("e1", case, seed=1))
    store.append_generation(_error_row("e2", case, seed=2))
    store.append_generation(_error_row("e2b", case, seed=2))
    agg = aggregate(store, cases)
    assert agg.generation_errors == 3
    assert agg.unrecovered_errors == 1


def test_unrecovered_errors_skip_models_with_no_success_at_all(tmp_path) -> None:
    """全件失敗して外したモデルの失敗行で、report を永久に失敗にしない。

    成功した生成が 1 件も無いモデルはレポートに出ない。その失敗行は、モデルを外して
    回し直しても成功に置き換わらないので、数えると抜け道が無くなる。
    成功が 1 件でもあるモデルの失敗は数える（全モデルが同じ数だけ失敗した穴を塞ぐ側）。
    """
    cases = cases_for(["a"])
    case = cases[0]
    store = _write_hashed(
        tmp_path,
        [("m1", "a", 1.0, {"seed": 1, "attempt": 0}), ("m2", "a", 1.0, {"seed": 1, "attempt": 0})],
        cases,
    )
    store.append_generation(_error_row("gone", case, model="m3", seed=1))
    store.append_generation(_error_row("kept", case, model="m2", seed=2))
    agg = aggregate(store, cases)
    assert agg.models == ["m1", "m2"]
    assert agg.unrecovered_errors == 1


def test_unrecovered_errors_count_a_model_the_last_run_still_targets(tmp_path) -> None:
    """直近の `qb run` が対象にしたモデルが全件失敗したら、数える。

    数えないと、片方のモデルだけ全件失敗した run が、そのモデルを欠いたまま成功になる。
    利用者がモデルを外して回し直せば `meta.json` の `models` から消えるので、数えなくなる。
    """
    cases = cases_for(["a"])
    case = cases[0]
    store = _write_hashed(tmp_path, [("m1", "a", 1.0, {"seed": 1, "attempt": 0})], cases)
    store.append_generation(_error_row("dead", case, model="m3", seed=1))
    assert aggregate(store, cases).unrecovered_errors == 0
    store.write_meta({"models": {"m1": {}, "m3": {}}})
    assert aggregate(store, cases).unrecovered_errors == 1
    store.write_meta({"models": {"m1": {}}})
    assert aggregate(store, cases).unrecovered_errors == 0


def test_is_stale_leaves_rows_of_undefined_cases_alone() -> None:
    """定義に無いケースは判定の対象外（比べる相手が無い）。呼び出し側が先に絞っていても契約は保つ。"""
    from quirkbench.report.aggregate import is_stale

    assert is_stale({"case_id": "gone", "prompt_hash": "OLD"}, {}) is False


def test_unrecovered_errors_skip_stale_and_unknown_cases(tmp_path) -> None:
    cases = cases_for(["a", "b"])
    store = _write_hashed(tmp_path, [("m1", "a", 1.0, {})], cases)
    store.append_generation(_error_row("e1", cases[0], prompt_hash="OLD"))
    store.append_generation(_error_row("e2", cases[1]))
    assert aggregate(store, cases[:1]).unrecovered_errors == 0
    assert aggregate(store, cases).unrecovered_errors == 1


def test_unrecovered_errors_count_rows_without_a_key_one_by_one(tmp_path) -> None:
    cases = cases_for(["a"])
    store = _write_hashed(tmp_path, [("m1", "a", 1.0, {})], cases)
    for gen_id in ("e1", "e2"):
        store.append_generation({"gen_id": gen_id, "case_id": "a", "error": "x"})
    assert aggregate(store, cases).unrecovered_errors == 2


# ------------------------------------------------- 過去の基盤失敗の 0 点行


def test_old_infra_score_rows_are_unscored_not_zero(tmp_path) -> None:
    """修正前に 0 点の行として書かれた基盤失敗は、スコアに入れず未採点に数える。"""
    cases = cases_for(["a"])
    store = _write_hashed(tmp_path, [("m1", "a", 1.0, {})], cases)
    store.append_generation(
        {
            "gen_id": "gx",
            "model": "m2",
            "model_digest": "digest-m2",
            "ollama_version": "0.32.13",
            "case_id": "a",
            "seed": 1,
            "prompt_hash": cases[0].prompt_hash,
            "options_hash": cases[0].options_hash,
            "response": "x",
        }
    )
    store.append_score(
        {
            "gen_id": "gx",
            "ts": "2026-08-26T00:00:00+00:00",
            "scorer_version": 9,
            "check_hash": cases[0].check_hash,
            "score": 0.0,
            "sub_metrics": {"verdict": "infra"},
        }
    )
    agg = aggregate(store, cases)
    assert agg.unscored == 1
    assert agg.cases[0].by_model == {"m1": 1.0}


# ------------------------------------------------- モデル間で件数が揃わないケース


def test_uneven_names_cases_where_counts_differ(tmp_path) -> None:
    """片方が 1 件少ない・片方が丸ごと居ない・揃っている、の 3 通り。集計値は変えない。"""
    store = build(
        tmp_path,
        [
            # a: m1 が 2 件、m2 が 1 件
            ("m1", "a", 1, 1.0),
            ("m1", "a", 2, 0.0),
            ("m2", "a", 1, 0.5),
            # b: m1 だけ
            ("m1", "b", 1, 1.0),
            # c: 揃っている
            ("m1", "c", 1, 1.0),
            ("m2", "c", 1, 0.0),
        ],
    )
    agg = aggregate(store, cases_for(["a", "b", "c"]))
    got = {u.case_id: u.n_by_model for u in agg.uneven}
    assert got == {"a": {"m1": 2, "m2": 1}, "b": {"m1": 1, "m2": 0}}
    assert [u.case_id for u in agg.uneven] == ["a", "b"]
    by_case = {c.case_id: c for c in agg.cases}
    assert by_case["a"].by_model == {"m1": 0.5, "m2": 0.5}


def test_uneven_is_empty_when_counts_match(tmp_path) -> None:
    store = build(tmp_path, [("m1", "a", 1, 1.0), ("m2", "a", 1, 0.0)])
    assert aggregate(store, cases_for(["a"])).uneven == []


# ----------------------------------- 1 件も生成されなかったケース (#12)


def _meta(store, *, models, case_ids=None):
    meta = {"models": {m: {} for m in models}}
    if case_ids is not None:
        meta["case_ids"] = case_ids
    store.write_meta(meta)


def test_unrun_names_a_case_with_no_generation_from_a_target_model(tmp_path) -> None:
    store = build(tmp_path, [("m1", "a", 1, 1.0), ("m2", "a", 1, 0.0)])
    _meta(store, models=["m1", "m2"], case_ids=["a", "b"])
    agg = aggregate(store, cases_for(["a", "b"]))
    assert [(u.case_id, u.models) for u in agg.unrun_cases] == [("b", ["m1", "m2"])]


def test_unrun_names_only_the_models_that_lack_the_case(tmp_path) -> None:
    store = build(tmp_path, [("m1", "a", 1, 1.0), ("m2", "a", 1, 0.0), ("m1", "b", 1, 1.0)])
    _meta(store, models=["m1", "m2"], case_ids=["a", "b"])
    agg = aggregate(store, cases_for(["a", "b"]))
    # b は m2 が欠ける。uneven が既に名指しするので unrun には出さない（二重報告しない）
    assert [u.case_id for u in agg.uneven] == ["b"]
    assert agg.unrun_cases == []


def test_unrun_names_a_model_that_uneven_does_not_show(tmp_path) -> None:
    """`uneven` が名指しするのは**どこかに生成があるモデル**だけ。1 件も生成の無いモデルは
    `n_by_model` に現れないので、同じケースが `uneven` に出ていても `unrun` が名指しする。
    """
    store = build(tmp_path, [("m1", "a", 1, 1.0), ("m1", "a", 2, 0.0), ("m2", "a", 1, 0.5)])
    _meta(store, models=["m1", "m2", "m3"], case_ids=["a"])
    agg = aggregate(store, cases_for(["a"]))
    assert {u.case_id: u.n_by_model for u in agg.uneven} == {"a": {"m1": 2, "m2": 1}}
    assert [(u.case_id, u.models) for u in agg.unrun_cases] == [("a", ["m3"])]


def test_unrun_is_skipped_without_recorded_case_ids(tmp_path) -> None:
    store = build(tmp_path, [("m1", "a", 1, 1.0), ("m2", "a", 1, 0.0)])
    _meta(store, models=["m1", "m2"])
    assert aggregate(store, cases_for(["a", "b"])).unrun_cases == []


def test_unrun_ignores_recorded_cases_missing_from_the_definitions(tmp_path) -> None:
    store = build(tmp_path, [("m1", "a", 1, 1.0)])
    _meta(store, models=["m1"], case_ids=["a", "gone"])
    assert aggregate(store, cases_for(["a"])).unrun_cases == []


def test_unrun_does_not_repeat_what_stale_only_already_names(tmp_path) -> None:
    store = build(tmp_path, [("m1", "a", 1, 1.0), ("m1", "b", 1, 1.0)])
    _meta(store, models=["m1"], case_ids=["a", "b"])
    cases = cases_for(["a", "b"])
    path = store.dir / "generations.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["prompt_hash"] = "OLD" if row["case_id"] == "b" else cases[0].prompt_hash
        row["options_hash"] = cases[0].options_hash
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    agg = aggregate(store, cases)
    assert agg.stale_only == ["b"]
    assert agg.unrun_cases == []


def test_unrun_does_not_repeat_unrecovered_errors(tmp_path) -> None:
    store = build(tmp_path, [("m1", "a", 1, 1.0)])
    cases = cases_for(["a", "b"])
    store.append_generation(_error_row("e1", cases[1]))
    _meta(store, models=["m1"], case_ids=["a", "b"])
    agg = aggregate(store, cases)
    assert agg.unrecovered_errors == 1
    assert agg.unrun_cases == []


def test_unrun_does_not_repeat_a_model_stale_only_models_names(tmp_path) -> None:
    """列ごと消えたモデルは `stale_only_models` が名指しする。全ケースに並べ直さない。"""
    store = build(tmp_path, [("m1", "a", 1, 1.0), ("m2", "a", 1, 0.0)])
    _meta(store, models=["m1", "m2"], case_ids=["a"])
    cases = cases_for(["a"])
    path = store.dir / "generations.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["prompt_hash"] = "OLD" if row["model"] == "m2" else cases[0].prompt_hash
        row["options_hash"] = cases[0].options_hash
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    agg = aggregate(store, cases)
    assert agg.stale_only_models == ["m2"]
    assert agg.unrun_cases == []

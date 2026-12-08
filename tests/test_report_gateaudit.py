"""ゲートの分離能を測る装置のテスト（FLB-QB-001 §19.7）。

**この装置は判定の閾値を持たない。** 持たせると、その定数を動かすだけで
「ゲートは効いている」と言えてしまう（`stability.py` と同じ規律）。
テストもそれを前提に、**数字が正しく出ること**だけを見る。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import ClassVar

import pytest

from quirkbench.cases import parse_case
from quirkbench.report import render_gateaudit
from quirkbench.report.gateaudit import (
    FALSE_REJECT_TARGET,
    CaseGate,
    GateAudit,
    auc,
    gate_audit,
    operating_point,
)
from quirkbench.scorers.ideate import OFFTOPIC_THRESHOLD
from quirkbench.store import RunStore


class TestAuc:
    def test_完全分離は_1(self) -> None:
        assert auc([0.8, 0.9], [0.1, 0.2]) == 1.0

    def test_完全逆転は_0(self) -> None:
        assert auc([0.1, 0.2], [0.8, 0.9]) == 0.0

    def test_同値だけなら_0_5(self) -> None:
        """**タイは 0.5 で数える。** 落とすと、同値だらけの分布が
        完全分離にも完全逆転にも見える。"""
        assert auc([0.5, 0.5], [0.5, 0.5]) == 0.5

    def test_半分重なると_0_5付近(self) -> None:
        assert auc([0.3, 0.7], [0.3, 0.7]) == 0.5

    def test_母数が空なら_nan(self) -> None:
        """**0/0 を 0.5 と書かない。** 無情報と未測定は違う（§14.7）。"""
        assert auc([], [0.1]) != auc([], [0.1])  # nan は自分自身と等しくない
        assert auc([0.1], []) != auc([0.1], [])


class TestOperatingPoint:
    def test_誤除外を許す件数だけ下から切る(self) -> None:
        """20 件・目標 5% なら 1 件だけ落とせる。"""
        positives = [i / 100 for i in range(20)]  # 0.00 .. 0.19
        threshold, _leak, rejected = operating_point(positives, [0.0], false_reject=0.05)
        assert threshold == pytest.approx(0.01)
        assert rejected == 1

    def test_件数が少なければ_1件も落とさない(self) -> None:
        """**切り上げない。** 10 件で 5% は 0.5 件だが、
        1 件落とすと実際の誤除外は 10% になり、目標を超える。"""
        positives = [i / 10 for i in range(10)]
        threshold, _leak, rejected = operating_point(positives, [0.0], false_reject=0.05)
        assert rejected == 0
        assert threshold == pytest.approx(0.0)

    def test_見逃し率は閾値以上の対照の割合(self) -> None:
        positives = [0.5] * 20
        controls = [0.1, 0.2, 0.6, 0.7]
        _threshold, leak, _rejected = operating_point(positives, controls, false_reject=0.05)
        assert leak == pytest.approx(0.5)

    def test_境界の対照は見逃しに数える(self) -> None:
        """**閾値ちょうどは通る**（ゲートは `< 閾値` で落とす）。
        見逃しを少なく見せる側に倒さない。"""
        positives = [0.5] * 20
        _threshold, leak, _rejected = operating_point(positives, [0.5], false_reject=0.05)
        assert leak == 1.0

    def test_目標は既定値を持つ(self) -> None:
        assert FALSE_REJECT_TARGET == 0.05


# --------------------------------------------------------------- 統合


class PlanarEmbedder:
    """本文を角度に写す埋め込み器。**類似度を意図した値に置ける**のがねらい。"""

    ANGLES: ClassVar[dict[str, float]] = {}

    @property
    def fingerprint(self) -> str:
        return "planar"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [
            [math.cos(self.ANGLES.get(t, 1.4)), math.sin(self.ANGLES.get(t, 1.4))] for t in texts
        ]


def ideate_case(case_id: str, task: str, lang: str, topic: str):
    return parse_case(
        {
            "id": case_id,
            "dim": "ideate",
            "task": task,
            "lang": lang,
            "prompt": "p",
            "failure": {"format": "none", "count": {"n": 3, "pattern": "numbered_list"}},
            "score": {
                "kind": "ideate",
                "count": {"n": 3, "pattern": "numbered_list"},
                "topic": topic,
                "coverage_terms": [["あ"]],
            },
        },
        Path(f"{case_id}.yaml"),
    )


def build_run(tmp_path, rows, *, run="r"):
    """``rows`` は ``(case_id, 応答本文)``。"""
    store = RunStore(tmp_path, run)
    store.dir.mkdir(parents=True, exist_ok=True)
    for index, (case_id, response) in enumerate(rows):
        store.append_generation(
            {
                "gen_id": f"g{index}",
                "model": "m",
                "case_id": case_id,
                "seed": 1000,
                "response": response,
                "error": None,
            }
        )
    return store


def numbered(*items: str) -> str:
    return "\n".join(f"{i + 1}. {t}" for i, t in enumerate(items))


class TestGateAudit:
    def test_対照が無ければ測らない(self, tmp_path) -> None:
        """**タスクが 1 つの次元では対照を作れない。** 0 と書かず、理由を出す。"""
        case = ideate_case("ideate-a-ja", "a", "ja", "お題A")
        store = build_run(tmp_path, [("ideate-a-ja", numbered("あさひ", "ゆうひ", "よあけ"))])
        result = gate_audit(store, [case], PlanarEmbedder())
        (row,) = result.cases
        assert not row.measurable
        assert "別の task が無い" in row.why_not
        assert result.skipped == ["ideate-a-ja"]

    def test_対訳ペアは対照にならない(self, tmp_path) -> None:
        """同じ `task` の別言語は「別のお題」ではない（§17.1）。"""
        cases = [
            ideate_case("ideate-a-ja", "a", "ja", "お題A"),
            ideate_case("ideate-a-en", "a", "en", "topicA"),
        ]
        store = build_run(
            tmp_path,
            [
                ("ideate-a-ja", numbered("あさひ", "ゆうひ", "よあけ")),
                ("ideate-a-en", numbered("dawn", "dusk", "noon")),
            ],
        )
        result = gate_audit(store, cases, PlanarEmbedder())
        for row in result.cases:
            assert not row.measurable
            assert row.control_cases == ()

    def test_対照は言語をまたがない(self, tmp_path) -> None:
        """またぐと類似度が構造的に低く出て、**ゲートが実際より良く見える**。"""
        cases = [
            ideate_case("ideate-a-ja", "a", "ja", "お題A"),
            ideate_case("ideate-b-ja", "b", "ja", "お題B"),
            ideate_case("ideate-b-en", "b", "en", "topicB"),
        ]
        store = build_run(
            tmp_path,
            [
                ("ideate-a-ja", numbered("あさ", "いち", "うみ")),
                ("ideate-b-ja", numbered("かぜ", "きし", "くも")),
                ("ideate-b-en", numbered("xx", "yy", "zz")),
            ],
        )
        result = gate_audit(store, cases, PlanarEmbedder())
        target = next(c for c in result.cases if c.case_id == "ideate-a-ja")
        assert target.control_cases == ("ideate-b-ja",)

    def test_分離できていれば見逃しは_0(self, tmp_path) -> None:
        embedder = PlanarEmbedder()
        embedder.ANGLES = {
            "お題A": 0.0,
            "あさ": 0.05,
            "いち": 0.05,
            "うみ": 0.05,
            "えき": 0.05,
            "かぜ": 1.5,
            "きし": 1.5,
            "くも": 1.5,
            "けや": 1.5,
        }
        cases = [
            ideate_case("ideate-a-ja", "a", "ja", "お題A"),
            ideate_case("ideate-b-ja", "b", "ja", "お題B"),
        ]
        store = build_run(
            tmp_path,
            [
                ("ideate-a-ja", numbered("あさ", "いち", "うみ", "えき")),
                ("ideate-b-ja", numbered("かぜ", "きし", "くも", "けや")),
            ],
        )
        result = gate_audit(store, cases, embedder)
        target = next(c for c in result.cases if c.case_id == "ideate-a-ja")
        assert target.measurable
        assert target.auc == 1.0
        assert target.control_leak == 0.0

    def test_分離できていなければ見逃しが出る(self, tmp_path) -> None:
        """**正例と対照が同じ角度なら、どこに閾値を置いても分けられない。**"""
        embedder = PlanarEmbedder()
        embedder.ANGLES = dict.fromkeys(
            ["あさ", "いち", "うみ", "えき", "かぜ", "きし", "くも", "けや"], 0.5
        )
        embedder.ANGLES["お題A"] = 0.0
        cases = [
            ideate_case("ideate-a-ja", "a", "ja", "お題A"),
            ideate_case("ideate-b-ja", "b", "ja", "お題B"),
        ]
        store = build_run(
            tmp_path,
            [
                ("ideate-a-ja", numbered("あさ", "いち", "うみ", "えき")),
                ("ideate-b-ja", numbered("かぜ", "きし", "くも", "けや")),
            ],
        )
        result = gate_audit(store, cases, embedder)
        target = next(c for c in result.cases if c.case_id == "ideate-a-ja")
        assert target.auc == 0.5
        assert target.control_leak == 1.0

    def test_生成が無いケースは理由を分けて出す(self, tmp_path) -> None:
        cases = [
            ideate_case("ideate-a-ja", "a", "ja", "お題A"),
            ideate_case("ideate-b-ja", "b", "ja", "お題B"),
        ]
        store = build_run(tmp_path, [("ideate-b-ja", numbered("かぜ", "きし", "くも"))])
        result = gate_audit(store, cases, PlanarEmbedder())
        target = next(c for c in result.cases if c.case_id == "ideate-a-ja")
        assert target.why_not == "この run に採点済みの生成が無い"

    def test_ideate_以外の次元は対象外(self, tmp_path) -> None:
        other = parse_case(
            {
                "id": "reason-x-ja",
                "dim": "reason",
                "task": "x",
                "lang": "ja",
                "prompt": "p",
                "failure": {"format": "none"},
                "score": {"kind": "numeric", "expect": 1},
            },
            Path("r.yaml"),
        )
        store = build_run(tmp_path, [("reason-x-ja", "1")])
        assert gate_audit(store, [other], PlanarEmbedder()).cases == []


class TestGateAuditStale:
    def test_旧応答の案は材料に入れない(self, tmp_path) -> None:
        """旧プロンプトへの応答を AUC に混ぜると、直した後のゲートを測れない。"""
        cases = [
            ideate_case("ideate-a-ja", "a", "ja", "お題A"),
            ideate_case("ideate-b-ja", "b", "ja", "お題B"),
        ]
        store = build_run(
            tmp_path,
            [
                ("ideate-a-ja", numbered("あさ", "いち", "うみ")),
                ("ideate-b-ja", numbered("かぜ", "きし", "くも")),
            ],
        )
        store.append_generation(
            {
                "gen_id": "old",
                "model": "m",
                "case_id": "ideate-a-ja",
                "seed": 1000,
                "prompt_hash": "OLD",
                "response": numbered("えき", "おか", "かお", "きく"),
                "error": None,
            }
        )
        result = gate_audit(store, cases, PlanarEmbedder())
        target = next(c for c in result.cases if c.case_id == "ideate-a-ja")
        assert target.positives == 3
        other = next(c for c in result.cases if c.case_id == "ideate-b-ja")
        assert other.controls == 3


# --------------------------------------------------------------- 描画（render_gateaudit）

NAN = math.nan


def gate_row(case_id: str = "ideate-a-ja", **overrides) -> CaseGate:
    base = {
        "case_id": case_id,
        "dim": "ideate",
        "task": "a",
        "lang": "ja",
        "positives": 20,
        "controls": 40,
        "control_cases": ("ideate-b-ja",),
        "auc": 0.91234,
        "threshold": 0.4312,
        "control_leak": 0.125,
        "rejected": 1,
        "current_reject_rate": 0.05,
        "why_not": None,
    }
    base.update(overrides)
    return CaseGate(**base)


def unmeasured_row(case_id: str, why: str) -> CaseGate:
    return gate_row(
        case_id,
        positives=0,
        controls=0,
        control_cases=(),
        auc=NAN,
        threshold=NAN,
        control_leak=NAN,
        rejected=0,
        current_reject_rate=NAN,
        why_not=why,
    )


def table_lines(md: str) -> list[str]:
    return [line for line in md.splitlines() if line.startswith("|")]


class TestRender:
    def test_空の入力でも見出しと表の枠だけは出る(self) -> None:
        md = render_gateaudit.render(GateAudit(run_id="r9"))
        assert md.startswith("# 脱線ゲートの検査 — run `r9`\n")
        assert md.endswith("\n")
        rows = table_lines(md)
        assert len(rows) == 2  # 見出し行と区切り行だけ。データ行は無い
        assert rows[1] == "| " + " | ".join(["---"] * 8) + " |"
        assert "## 測っていないもの" not in md

    def test_見出し行は現行の閾値を載せる(self) -> None:
        header = table_lines(render_gateaudit.render(GateAudit(run_id="r")))[0]
        assert header == (
            "| ケース | 言語 | 正例 | 対照 | `AUC` | 運用点 | 見逃し | "
            f"現行の誤除外（閾値 {OFFTOPIC_THRESHOLD}） |"
        )

    def test_閾値は審査対象の値を使う(self) -> None:
        header = table_lines(render_gateaudit.render(GateAudit(run_id="r", threshold_in_use=0.25)))[
            0
        ]
        assert header.endswith("現行の誤除外（閾値 0.25） |")

    def test_1件の行は列ごとに丸めて並ぶ(self) -> None:
        md = render_gateaudit.render(GateAudit(run_id="r", cases=[gate_row()]))
        rows = table_lines(md)
        assert len(rows) == 3
        # AUC と運用点は小数 3 桁、割合は小数 1 桁の %
        assert rows[2] == "| `ideate-a-ja` | ja | 20 | 40 | 0.912 | 0.431 | 12.5% | 5.0% |"
        assert "## 測っていないもの" not in md

    def test_複数件は与えた順に並び_合計行と順位列を置かない(self) -> None:
        cases = [
            gate_row("ideate-z-ja"),
            gate_row("ideate-a-ja"),
            gate_row("ideate-m-en", lang="en"),
        ]
        rows = table_lines(render_gateaudit.render(GateAudit(run_id="r", cases=cases)))[2:]
        assert [r.split(" | ")[0] for r in rows] == [
            "| `ideate-z-ja`",
            "| `ideate-a-ja`",
            "| `ideate-m-en`",
        ]
        assert rows[2].split(" | ")[1] == "en"
        assert all(r.count("|") == 9 for r in rows)  # 8 列。合計・順位の列は増えない

    def test_欠けた値は_0_と書かずダッシュで出す(self) -> None:
        row = unmeasured_row("ideate-c-en", "対照を作れない")
        rows = table_lines(render_gateaudit.render(GateAudit(run_id="r", cases=[row])))
        # 正例 0 は件数なので 0。対照 0 は「測っていない」なのでダッシュ。nan も全部ダッシュ
        assert rows[2] == "| `ideate-c-en` | ja | 0 | — | — | — | — | — |"

    def test_一部だけ欠けた行は欠けた欄だけがダッシュになる(self) -> None:
        row = gate_row(auc=NAN, control_leak=NAN)
        rows = table_lines(render_gateaudit.render(GateAudit(run_id="r", cases=[row])))
        assert rows[2] == "| `ideate-a-ja` | ja | 20 | 40 | — | 0.431 | — | 5.0% |"

    def test_測れないケースは数値が残っていても数値列をダッシュにする(self) -> None:
        # 正例が 1 件のケース。値が入っていても `measurable` が False なら読ませない
        row = gate_row(positives=1, why_not="形態フィルタを通った案が 1 件しかない")
        assert not row.measurable
        md = render_gateaudit.render(GateAudit(run_id="r", cases=[row]))
        assert table_lines(md)[2] == "| `ideate-a-ja` | ja | 1 | 40 | — | — | — | — |"
        # 行は残り、測っていないものの節にも出る
        assert "- `ideate-a-ja` — 形態フィルタを通った案が 1 件しかない" in md

    def test_値が_0_の割合と_AUC_はダッシュにしない(self) -> None:
        row = gate_row(auc=0.0, control_leak=0.0, current_reject_rate=0.0, threshold=0.0)
        rows = table_lines(render_gateaudit.render(GateAudit(run_id="r", cases=[row])))
        assert rows[2] == "| `ideate-a-ja` | ja | 20 | 40 | 0.000 | 0.000 | 0.0% | 0.0% |"

    def test_測っていないものは理由つきで節に並べる(self) -> None:
        cases = [
            gate_row("ideate-a-ja"),
            unmeasured_row("ideate-c-en", "同じ言語に別の task が無い"),
            unmeasured_row("ideate-d-en", "この run に採点済みの生成が無い"),
        ]
        md = render_gateaudit.render(GateAudit(run_id="r", cases=cases))
        head, _, tail = md.partition("## 測っていないもの")
        assert "- `ideate-c-en` — 同じ言語に別の task が無い" in tail
        assert "- `ideate-d-en` — この run に採点済みの生成が無い" in tail
        assert tail.index("ideate-c-en") < tail.index("ideate-d-en")
        # 測れたケースは節に載せない。表には測れなかった行も載る（落とさない）
        assert "ideate-a-ja" not in tail
        assert len(table_lines(head)) == 5
        assert md.endswith("\n")

    def test_合否の線を引かないことを読み方に書く(self) -> None:
        md = render_gateaudit.render(GateAudit(run_id="r"))
        assert "合否の線は引いていない" in md
        assert f"{FALSE_REJECT_TARGET:.0%}" in md

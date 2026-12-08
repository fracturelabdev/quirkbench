"""コマンドライン。異常系で人が読めるメッセージを出すことまで含めて確認する。"""

import json
from pathlib import Path

import pytest
import yaml

from quirkbench import cli
from quirkbench.store import RunStore
from tests.test_runner_integration import FakeOllama

CASE = {
    "id": "a",
    "dim": "reason",
    "task": "t",
    "lang": "ja",
    "prompt": "p",
    "score": {"kind": "exact"},
}


@pytest.fixture
def workspace(tmp_path: Path):
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "a.yaml").write_text(yaml.safe_dump(CASE), encoding="utf-8")
    return tmp_path


def _argv(workspace: Path, *extra: str) -> list[str]:
    return [
        "run",
        "--models",
        "m",
        "--cases",
        str(workspace / "cases"),
        "--runs",
        str(workspace / "runs"),
        "--repeats",
        "2",
        *extra,
    ]


def test_version_flag_exits_cleanly():
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0


def test_run_generates_and_reports(workspace, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Ollama", lambda host: FakeOllama())
    assert cli.main(_argv(workspace)) == 0
    assert "生成 2" in capsys.readouterr().out


def test_second_run_skips(workspace, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Ollama", lambda host: FakeOllama())
    cli.main(_argv(workspace))
    capsys.readouterr()
    cli.main(_argv(workspace))
    assert "スキップ 2" in capsys.readouterr().out


def test_status_reports_counts(workspace, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Ollama", lambda host: FakeOllama())
    cli.main(_argv(workspace))
    capsys.readouterr()
    assert cli.main(["status", "--runs", str(workspace / "runs")]) == 0
    assert "有効 2" in capsys.readouterr().out


def test_status_on_missing_run_is_an_error(tmp_path, capsys):
    assert cli.main(["status", "--runs", str(tmp_path)]) == 1
    assert "存在しない" in capsys.readouterr().out


def test_dim_filter_that_matches_nothing_is_an_error(workspace, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Ollama", lambda host: FakeOllama())
    assert cli.main(_argv(workspace, "--dims", "ideate")) == 2
    assert "エラー" in capsys.readouterr().err


def test_bad_case_directory_is_an_error(tmp_path, capsys):
    assert cli.main(["run", "--models", "m", "--cases", str(tmp_path / "none")]) == 2
    assert "エラー" in capsys.readouterr().err


def test_lock_conflict_is_reported(workspace, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Ollama", lambda host: FakeOllama())
    held = RunStore(workspace / "runs", "main")
    held.__enter__()
    try:
        assert cli.main(_argv(workspace)) == 2
        assert "実行中" in capsys.readouterr().err
    finally:
        held.__exit__()


def test_digest_drift_is_reported(workspace, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Ollama", lambda host: FakeOllama(digest="d1"))
    cli.main(_argv(workspace))
    monkeypatch.setattr(cli, "Ollama", lambda host: FakeOllama(digest="d2"))
    capsys.readouterr()
    assert cli.main(_argv(workspace)) == 2
    assert "digest" in capsys.readouterr().err


def test_digest_drift_can_be_overridden(workspace, monkeypatch):
    monkeypatch.setattr(cli, "Ollama", lambda host: FakeOllama(digest="d1"))
    cli.main(_argv(workspace))
    monkeypatch.setattr(cli, "Ollama", lambda host: FakeOllama(digest="d2"))
    assert cli.main(_argv(workspace, "--allow-digest-drift")) == 0


# ---------------------------------------------------------------- qb score


def _write_case(root: Path) -> None:
    (root / "instruct").mkdir(parents=True)
    (root / "instruct" / "c.yaml").write_text(
        yaml.safe_dump(
            {
                "id": "c1",
                "dim": "instruct",
                "task": "t",
                "lang": "ja",
                "prompt": "p",
                "failure": {"format": "json", "extract": "fenced_or_first_object", "min_tokens": 4},
                "score": {
                    "kind": "json_schema",
                    "schema": {
                        "type": "object",
                        "required": ["age"],
                        "properties": {"age": {"type": "integer"}},
                    },
                    "expect": {"age": 42},
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )


def _write_generation(runs: Path, response: str) -> None:
    run_dir = runs / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "generations.jsonl").write_text(
        json.dumps(
            {
                "gen_id": "g1",
                "case_id": "c1",
                "response": response,
                "done_reason": "stop",
                "eval_count": 20,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def test_score_command_writes_scores(tmp_path, capsys):
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _write_case(cases)
    _write_generation(runs, '{"age": 42}')

    rc = cli.main(["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)])
    assert rc == 0
    assert "採点 1" in capsys.readouterr().out

    rows = [json.loads(line) for line in (runs / "r1" / "scores.jsonl").read_text().splitlines()]
    assert rows[0]["score"] == 1.0


def test_score_command_is_idempotent(tmp_path, capsys):
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _write_case(cases)
    _write_generation(runs, '{"age": 42}')

    cli.main(["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)])
    capsys.readouterr()
    cli.main(["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)])
    assert "採点済みスキップ 1" in capsys.readouterr().out


def test_score_command_missing_run(tmp_path, capsys):
    cases = tmp_path / "cases"
    _write_case(cases)
    rc = cli.main(
        ["score", "--run", "nope", "--cases", str(cases), "--runs", str(tmp_path / "runs")]
    )
    assert rc == 2
    assert "存在しない" in capsys.readouterr().err


# ------------------------------------------------- lint-cases / score のゲート


def test_lint_cases_passes_on_bundled_cases(capsys) -> None:  # type: ignore[no-untyped-def]
    from quirkbench.cli import main

    assert main(["lint-cases", "--cases", "cases"]) == 0
    assert "指摘 0 件" in capsys.readouterr().out


def test_lint_cases_fails_on_broken_case(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    """**ゲートは落ちなければゲートではない。**"""
    from quirkbench.cli import main

    root = tmp_path / "cases" / "code-gen"
    root.mkdir(parents=True)
    (root / "bad.yaml").write_text(
        "id: bad\ndim: code-gen\nlang: ja\ntask: bad\nprompt: p\n"
        "options: {num_predict: 512}\n"
        "failure: {format: python, extract: fenced_or_whole, language: none, min_tokens: 20}\n"
        "score:\n  kind: pytest\n  entry_point: f\n  timeout_seconds: 2\n"
        "  test: |\n    def check(c):\n        assert c(1) == 1\n"
        "  reference: |\n    def f(x):\n        return x\n",
        encoding="utf-8",
    )
    assert main(["lint-cases", "--cases", str(tmp_path / "cases")]) == 1
    assert "timeout_range" in capsys.readouterr().err


def test_score_refuses_code_gen_on_non_darwin(tmp_path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    """境界の無い環境で `code-gen` を採点しない。**黙って素で走らせない。**"""
    from quirkbench import gate
    from quirkbench.cli import main
    from quirkbench.store import RunStore

    monkeypatch.setattr(gate.sys, "platform", "linux")
    with RunStore(tmp_path / "runs", "r") as store:
        store.append_generation({"gen_id": "g", "case_id": "code-gen-two-sum-ja", "response": "x"})
    code = main(
        [
            "score",
            "--run",
            "r",
            "--runs",
            str(tmp_path / "runs"),
            "--cases",
            "cases",
            "--dims",
            "code-gen",
        ]
    )
    assert code == 2
    assert "macOS 専用" in capsys.readouterr().err


# ------------------------------------------------------------- report


def _write_profile_run(runs: Path) -> None:
    """2 モデル × 2 ケース。片方は全モデル満点で識別力なしにする。"""
    run_dir = runs / "r1"
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    index = 0
    for model in ["m-a", "m-b"]:
        for case_id in ["c1", "c2"]:
            # c1 だけモデル間で応答を変えて識別力を持たせる。c2 は両モデルとも
            # 正解にして「全モデル満点（ceiling）」を作る
            wrong = case_id == "c1" and model == "m-b"
            response = '{"age": 1}' if wrong else '{"age": 42}'
            index += 1
            lines.append(
                json.dumps(
                    {
                        "gen_id": f"g{index}",
                        "model": model,
                        "model_digest": f"digest-{model}",
                        "ollama_version": "0.32.13",
                        "case_id": case_id,
                        "seed": 1000,
                        "response": response,
                        "done_reason": "stop",
                        "eval_count": 20,
                        "eval_duration_ns": 100_000_000,
                        "prompt_eval_count": 5,
                        "prompt_eval_duration_ns": 10_000_000,
                        "load_duration_ns": 1_000_000,
                        "wall_seconds": 0.1,
                    },
                    ensure_ascii=False,
                )
            )
    (run_dir / "generations.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_two_cases(cases: Path) -> None:
    cases.mkdir(parents=True, exist_ok=True)
    for case_id in ["c1", "c2"]:
        (cases / f"{case_id}.yaml").write_text(
            yaml.safe_dump(
                {
                    "id": case_id,
                    "dim": "instruct",
                    "task": "t",
                    "lang": "ja",
                    "prompt": f"p-{case_id}",
                    "failure": {"format": "json"},
                    "score": {
                        "kind": "json_schema",
                        "schema": {"type": "object"},
                        "expect": {"age": 42},
                    },
                },
                allow_unicode=True,
            ),
            encoding="utf-8",
        )


def test_report_writes_both_files(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    cli.main(["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)])
    capsys.readouterr()

    rc = cli.main(
        ["report", "--run", "r1", "--cases", str(cases), "--runs", str(runs), "--out", str(out)]
    )
    assert rc == 0
    assert (out / "r1" / "report.md").exists()
    assert (out / "r1" / "compare.md").exists()


def test_report_names_the_non_discriminating_case(tmp_path, capsys):
    """**識別力なしは件数だけでなく ID と理由を出す**（§14.3）。"""
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    cli.main(["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)])
    capsys.readouterr()

    cli.main(
        ["report", "--run", "r1", "--cases", str(cases), "--runs", str(runs), "--out", str(out)]
    )
    stdout = capsys.readouterr().out
    assert "識別力なし: c2（ceiling）" in stdout


def test_report_warns_when_z_rests_on_one_case(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    cli.main(["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)])
    capsys.readouterr()

    cli.main(
        ["report", "--run", "r1", "--cases", str(cases), "--runs", str(runs), "--out", str(out)]
    )
    assert "z は要注意" in capsys.readouterr().out


def test_report_warns_about_unscored_generations(tmp_path, capsys):
    """**採点し直し忘れに気づけるようにする**（§14.2）。"""
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)

    rc = cli.main(
        ["report", "--run", "r1", "--cases", str(cases), "--runs", str(runs), "--out", str(out)]
    )
    # 部分的な結果は成功として返さない。ただし report.md は書いたうえで 1 を返す
    assert rc == 1
    assert (out / "r1" / "report.md").exists()
    assert "採点行が見つからない生成が 4 件" in capsys.readouterr().out


def test_report_rejects_a_run_with_mixed_conditions(tmp_path, capsys):
    """**差し引かれるのが難易度でなくなる**（§14.1）。"""
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    with (runs / "r1" / "generations.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "gen_id": "drift",
                    "model": "m-a",
                    "model_digest": "SOMETHING-ELSE",
                    "ollama_version": "0.32.13",
                    "case_id": "c1",
                    "seed": 1000,
                }
            )
            + "\n"
        )
    rc = cli.main(
        ["report", "--run", "r1", "--cases", str(cases), "--runs", str(runs), "--out", str(out)]
    )
    assert rc == 2
    assert "モデルの中身が変わっている" in capsys.readouterr().err


def test_report_on_missing_run_is_an_error(tmp_path, capsys):
    cases = tmp_path / "cases"
    _write_two_cases(cases)
    rc = cli.main(
        ["report", "--run", "nope", "--cases", str(cases), "--runs", str(tmp_path / "runs")]
    )
    assert rc == 2
    assert "存在しない" in capsys.readouterr().err


# ------------------------------------------------------ gate-audit（§19.7）


def test_gate_audit_on_missing_run_is_an_error(tmp_path, capsys):
    assert (
        cli.main(
            [
                "gate-audit",
                "--run",
                "none",
                "--runs",
                str(tmp_path),
                "--cases",
                str(tmp_path / "cases"),
            ]
        )
        == 2
    )


def test_gate_audit_without_gated_cases_is_an_error(workspace, capsys):
    """**ゲートを持つケースが無い run で 0 を返さない。**

    返すと「測って問題なかった」と読める。
    """
    runs = workspace / "runs"
    (runs / "r").mkdir(parents=True)
    assert (
        cli.main(
            [
                "gate-audit",
                "--run",
                "r",
                "--runs",
                str(runs),
                "--cases",
                str(workspace / "cases"),
            ]
        )
        == 2
    )
    assert "ゲートを持つケースが無い" in capsys.readouterr().err


# ------------------------------------------- 部分的な結果を成功として返さない（終了コード）


def _score_argv(cases: Path, runs: Path, *extra: str) -> list[str]:
    return ["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs), *extra]


def _report_argv(cases: Path, runs: Path, out: Path) -> list[str]:
    return ["report", "--run", "r1", "--cases", str(cases), "--runs", str(runs), "--out", str(out)]


def _append_generation(runs: Path, row: dict) -> None:
    with (runs / "r1" / "generations.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


@pytest.mark.parametrize("field", ["infra", "unsupported"])
def test_score_exits_1_on_infra_or_unsupported(tmp_path, monkeypatch, capsys, field):
    from quirkbench.scoring import ScoreSummary

    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _write_case(cases)
    _write_generation(runs, '{"age": 42}')
    summary = ScoreSummary(total=1)
    if field == "infra":
        summary.infra = 1
        summary.infra_details = {"spawn failed": 1, "": 2}
    else:
        summary.unsupported = {"k": 1}
    monkeypatch.setattr(cli, "score_run", lambda *a, **k: summary)

    assert cli.main(_score_argv(cases, runs)) == 1
    if field == "infra":
        out = capsys.readouterr().out
        assert "基盤失敗で採点していない: 1 件" in out
        assert "spawn failed: 1 件" in out
        assert "理由なし: 2 件" in out


def test_score_exits_0_when_everything_was_scored(tmp_path):
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _write_case(cases)
    _write_generation(runs, '{"age": 42}')
    assert cli.main(_score_argv(cases, runs)) == 0


def test_score_does_not_fail_on_generations_of_removed_cases(tmp_path, capsys):
    """定義の無い生成は件数を出すだけで、失敗にしない。

    ケースを消したり改名したりした run では、その行は追記専用の jsonl から消えない。
    失敗にすると採点をやり直しても永久に 1 になる（`qb report` の `undefined` と揃える）。
    """
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _write_case(cases)
    _write_generation(runs, '{"age": 42}')
    _append_generation(
        runs, {"gen_id": "g2", "case_id": "gone", "response": "x", "done_reason": "stop"}
    )
    assert cli.main(_score_argv(cases, runs)) == 0
    assert "ケース定義が見つからない 'gone': 1 件" in capsys.readouterr().out
    assert cli.main(_score_argv(cases, runs, "--ids", "c1")) == 0
    assert cli.main(_score_argv(cases, runs, "--dims", "instruct")) == 0


def test_score_generation_errors_do_not_change_the_exit_code(tmp_path):
    """`qb run` が既に 1 を返す。再開で成功した生成の過去の失敗行も数えるので、入れない。"""
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _write_case(cases)
    _write_generation(runs, '{"age": 42}')
    _append_generation(runs, {"gen_id": "g2", "case_id": "c1", "error": "timeout"})
    assert cli.main(_score_argv(cases, runs)) == 0


def test_report_exits_0_when_stale_rows_remain_after_a_rerun(tmp_path, capsys):
    """直して作り直したあとも、古い行は追記専用の jsonl から消えない。件数の警告だけ出す。"""
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    cli.main(_score_argv(cases, runs))
    _append_generation(
        runs,
        {
            "gen_id": "old",
            "model": "m-a",
            "model_digest": "digest-m-a",
            "ollama_version": "0.32.13",
            "case_id": "c1",
            "seed": 5,
            "prompt_hash": "OLD",
            "response": "x",
        },
    )
    capsys.readouterr()

    assert cli.main(_report_argv(cases, runs, out)) == 0
    assert "現行のケース定義と合わない生成が 1 件" in capsys.readouterr().err
    # 旧プロンプトの行だけが持つ小さい seed を、比較ビューの seed に選ばない
    assert "seed = 1000" in (out / "r1" / "compare.md").read_text(encoding="utf-8")


def test_report_exits_1_when_a_case_has_only_stale_rows(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    # c2 の生成を全部旧プロンプトのものにする（作り直していない）
    path = runs / "r1" / "generations.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["case_id"] == "c2":
            row["prompt_hash"] = "OLD"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    cli.main(_score_argv(cases, runs))
    capsys.readouterr()

    assert cli.main(_report_argv(cases, runs, out)) == 1
    err = capsys.readouterr().err
    assert "現行のケース定義で作った生成が 1 件も無いケース c2" in err
    assert "qb run で作り直すこと" in err
    assert "`c2`" in (out / "r1" / "report.md").read_text(encoding="utf-8")


def test_report_exits_1_when_a_model_has_only_stale_rows(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    # m-b の生成を全部旧プロンプトのものにする（m-a だけ作り直した形）
    path = runs / "r1" / "generations.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["model"] == "m-b":
            row["prompt_hash"] = "OLD"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    cli.main(_score_argv(cases, runs))
    capsys.readouterr()

    assert cli.main(_report_argv(cases, runs, out)) == 1
    assert "現行のケース定義で作った生成が 1 件も無いモデル m-b" in capsys.readouterr().err
    assert "`m-b`" in (out / "r1" / "report.md").read_text(encoding="utf-8")


def test_report_exits_0_when_rows_of_a_removed_case_remain(tmp_path, capsys):
    """ケースを消した run を永久に失敗にしない。件数の警告だけ出す。"""
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    cli.main(_score_argv(cases, runs))
    _append_generation(
        runs,
        {
            "gen_id": "gone",
            "model": "m-a",
            "model_digest": "digest-m-a",
            "ollama_version": "0.30.0",
            "case_id": "removed-case",
            "seed": 1000,
            "response": "x",
        },
    )
    capsys.readouterr()

    assert cli.main(_report_argv(cases, runs, out)) == 0
    assert "ケース定義に無い生成が 1 件" in capsys.readouterr().err


def _append_key_rows(cases: Path, runs: Path, *, with_success: bool) -> None:
    """c1 の seed 1001 を 2 モデルとも失敗させる。``with_success`` なら再開で成功した形にする。"""
    from quirkbench.cases import load_cases

    case = next(c for c in load_cases(cases) if c.id == "c1")
    for model in ["m-a", "m-b"]:
        row = {
            "model": model,
            "model_digest": f"digest-{model}",
            "ollama_version": "0.32.13",
            "case_id": "c1",
            "seed": 1001,
            "prompt_hash": case.prompt_hash,
            "options_hash": case.options_hash,
            "attempt": 0,
        }
        _append_generation(runs, {**row, "gen_id": f"e-{model}", "error": "timeout"})
        if with_success:
            _append_generation(
                runs,
                {
                    **row,
                    "gen_id": f"ok-{model}",
                    "response": '{"age": 42}',
                    "done_reason": "stop",
                    "eval_count": 20,
                },
            )


def test_report_exits_0_when_a_failed_generation_succeeded_on_resume(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    _append_key_rows(cases, runs, with_success=True)
    cli.main(_score_argv(cases, runs))
    capsys.readouterr()

    assert cli.main(_report_argv(cases, runs, out)) == 0
    assert "成功していない生成失敗" not in capsys.readouterr().err


def test_report_exits_1_when_failures_are_the_same_in_every_model(tmp_path, capsys):
    """全モデルが同じ数だけ失敗すると件数は揃って見える。`uneven` には出ない。"""
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    _append_key_rows(cases, runs, with_success=False)
    cli.main(_score_argv(cases, runs))
    capsys.readouterr()

    assert cli.main(_report_argv(cases, runs, out)) == 1
    err = capsys.readouterr().err
    assert "再開しても成功していない生成失敗が 2 件。qb run を回し直すこと" in err
    assert "件数が揃っていない" not in err
    text = (out / "r1" / "report.md").read_text(encoding="utf-8")
    assert "再開しても成功していない生成失敗: **2** 件" in text


def test_report_exits_1_on_uneven_and_names_the_case(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    _append_generation(
        runs,
        {
            "gen_id": "extra",
            "model": "m-a",
            "model_digest": "digest-m-a",
            "ollama_version": "0.32.13",
            "case_id": "c1",
            "seed": 1001,
            "response": '{"age": 42}',
            "done_reason": "stop",
            "eval_count": 20,
        },
    )
    cli.main(_score_argv(cases, runs))
    capsys.readouterr()

    assert cli.main(_report_argv(cases, runs, out)) == 1
    err = capsys.readouterr().err
    assert "c1" in err
    assert "m-a=2" in err
    assert "m-b=1" in err
    assert (out / "r1" / "report.md").exists()


def test_report_exits_0_when_complete(tmp_path):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    cli.main(_score_argv(cases, runs))
    assert cli.main(_report_argv(cases, runs, out)) == 0


# ------------------------------------------------ 壊れた meta / 中断した run (#12)

CORRUPT_META = '{"run_id": "r", "mod'


def test_run_reports_a_corrupt_meta_with_exit_1(workspace, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Ollama", lambda host: FakeOllama())
    meta = workspace / "runs" / "m" / "meta.json"
    meta.parent.mkdir(parents=True)
    meta.write_text(CORRUPT_META, encoding="utf-8")
    assert cli.main(_argv(workspace, "--run", "m")) == 1
    err = capsys.readouterr().err
    assert str(meta) in err
    assert "Traceback" not in err


def test_score_reports_a_corrupt_meta_with_exit_1(tmp_path, capsys):
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _write_two_cases(cases)
    _write_profile_run(runs)
    # 実行採点も埋め込みも無いケースでは meta を読まないので、読む経路に乗せる
    meta = runs / "r1" / "meta.json"
    meta.write_text(CORRUPT_META, encoding="utf-8")
    assert cli.main(["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)]) == 1
    err = capsys.readouterr().err
    assert str(meta) in err
    assert "Traceback" not in err


def test_report_reports_a_corrupt_meta_with_exit_1(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    meta = runs / "r1" / "meta.json"
    meta.write_text(CORRUPT_META, encoding="utf-8")
    assert cli.main(_report_argv(cases, runs, out)) == 1
    err = capsys.readouterr().err
    assert str(meta) in err
    assert "Traceback" not in err


def test_report_exits_1_when_a_recorded_case_was_never_generated(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    cli.main(_score_argv(cases, runs))
    capsys.readouterr()
    store = RunStore(runs, "r1")
    store.write_meta({"models": {"m-a": {}, "m-b": {}}, "case_ids": ["c1", "c2", "c3"]})
    # c3 は定義があるが 1 件も生成されていない
    _write_case_file(cases, "c3")

    assert cli.main(_report_argv(cases, runs, out)) == 1
    err = capsys.readouterr().err
    assert "c3" in err
    assert "1 件も生成されていない" in err
    assert "`c3`" in (out / "r1" / "report.md").read_text(encoding="utf-8")


def test_report_exits_0_for_an_old_run_without_case_ids(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    cli.main(_score_argv(cases, runs))
    RunStore(runs, "r1").write_meta({"models": {"m-a": {}, "m-b": {}}})
    _write_case_file(cases, "c3")
    capsys.readouterr()
    assert cli.main(_report_argv(cases, runs, out)) == 0


def _write_case_file(cases: Path, case_id: str) -> None:
    (cases / f"{case_id}.yaml").write_text(
        yaml.safe_dump(
            {
                "id": case_id,
                "dim": "instruct",
                "task": "t",
                "lang": "ja",
                "prompt": f"p-{case_id}",
                "failure": {"format": "json"},
                "score": {
                    "kind": "json_schema",
                    "schema": {"type": "object"},
                    "expect": {"age": 42},
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

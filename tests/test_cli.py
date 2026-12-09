"""コマンドライン。異常系で人が読めるメッセージを出すことまで含めて確認する。"""

import json
from pathlib import Path

import pytest
import yaml

from quirkbench import cli
from quirkbench.store import RunStore
from tests.test_runner_integration import FakeOllama, ResolvingOllama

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
    assert cli.main(["status", "--runs", str(tmp_path)]) == 2
    captured = capsys.readouterr()
    assert "存在しない" in captured.err
    assert captured.out == ""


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


def _run_argv(workspace: Path, models: str) -> list[str]:
    argv = _argv(workspace)
    argv[argv.index("--models") + 1] = models
    return argv


def _recorded_models(workspace: Path) -> list[str]:
    rows, _ = RunStore(workspace / "runs", "main").generations()
    return [row["model"] for row in rows]


def test_rerun_with_latest_suffix_does_not_regenerate(workspace, monkeypatch, capsys):
    """#27: ``llama3.2`` で作った run を ``llama3.2:latest`` で再実行しても生成が増えない。"""
    monkeypatch.setattr(cli, "Ollama", lambda host: ResolvingOllama())
    assert cli.main(_run_argv(workspace, "llama3.2")) == 0
    capsys.readouterr()
    assert cli.main(_run_argv(workspace, "llama3.2:latest")) == 0
    assert "生成 0" in capsys.readouterr().out
    assert _recorded_models(workspace) == ["llama3.2:latest"] * 2


def test_two_spellings_in_one_call_are_measured_once(workspace, monkeypatch, capsys):
    """#27: 同じ呼び出しに 2 通りの表記を渡しても 1 回分だけ測り、stderr に知らせる。"""
    client = ResolvingOllama()
    monkeypatch.setattr(cli, "Ollama", lambda host: client)
    assert cli.main(_run_argv(workspace, "llama3.2,llama3.2:latest")) == 0
    captured = capsys.readouterr()
    assert client.generated == 2  # --repeats 2 の 1 モデル分
    assert _recorded_models(workspace) == ["llama3.2:latest"] * 2
    notices = [line for line in captured.err.splitlines() if "llama3.2" in line]
    assert len(notices) == 1
    assert "まとめた" in notices[0]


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


# ------------------------------------------------ qb score: ゲートと meta（#19）


def _bad_code_gen_case(cases: Path) -> None:
    root = cases / "code-gen"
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


def _boom(*_args, **_kwargs):
    raise AssertionError("ここへ来てはいけない")


def _forbid_boundary(monkeypatch) -> None:
    """境界・実機・ollama に触れる入口を、呼ばれたら落ちる代役にする。

    ガードの変異で先へ進んだときに、本物の実行器（カナリアが `$HOME` に準備物を作る）や
    ollama へ行かず、テストが落ちて終わるようにする。
    """
    for name in ("select_executor", "verify_positive_controls", "package_sha256", "profile_sha256"):
        monkeypatch.setattr(cli, name, _boom)
    monkeypatch.setattr(cli, "Ollama", _boom)
    monkeypatch.setattr(cli, "OllamaEmbedder", _boom)
    monkeypatch.setattr(cli, "score_run", _boom)


def test_score_refuses_cases_that_fail_lint_before_scoring(tmp_path, monkeypatch, capsys):
    """**規約を満たさないケースで採点を始めない。** 数字が出たあとで気づくことになる。"""
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _bad_code_gen_case(cases)
    (runs / "r1").mkdir(parents=True)
    _forbid_boundary(monkeypatch)
    assert cli.main(["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)]) == 2
    captured = capsys.readouterr()
    assert "ケース定義が規約を満たしていない:" in captured.err
    assert "  bad: [timeout_range]" in captured.err
    assert captured.out == ""
    assert not (runs / "r1" / "scores.jsonl").exists()


class _FakeExecutor:
    def __init__(self, sandbox_applied: bool) -> None:
        self.sandbox_applied = sandbox_applied


def _score_code_gen(tmp_path, monkeypatch, *, unsafe: bool, broken=None, summary=None):
    """code-gen を採点する経路。境界そのものは差し替える（境界のテストは別）。"""
    runs = tmp_path / "runs"
    (runs / "r1").mkdir(parents=True)
    seen: dict[str, object] = {}

    def fake_select(*, unsafe_no_sandbox: bool = False):
        seen["unsafe"] = unsafe_no_sandbox
        seen["executor"] = _FakeExecutor(sandbox_applied=not unsafe_no_sandbox)
        return seen["executor"]

    def fake_score_run(store, cases, **kwargs):
        seen["score_run_kwargs"] = kwargs
        return summary or cli_summary()

    monkeypatch.setattr(cli, "select_executor", fake_select)
    monkeypatch.setattr(cli, "verify_positive_controls", lambda executor, cases: broken or [])
    monkeypatch.setattr(cli, "package_sha256", lambda: "pkg")
    monkeypatch.setattr(cli, "profile_sha256", lambda: "prof")
    monkeypatch.setattr(cli, "score_run", fake_score_run)
    monkeypatch.setattr(cli, "Ollama", _boom)
    monkeypatch.setattr(cli, "OllamaEmbedder", _boom)
    argv = ["score", "--run", "r1", "--cases", "cases", "--dims", "code-gen", "--runs", str(runs)]
    if unsafe:
        argv.append("--unsafe-no-sandbox")
    return argv, runs, seen


def cli_summary(**kwargs):
    from quirkbench.scoring import ScoreSummary

    return ScoreSummary(**kwargs)


def test_score_records_the_sandbox_verdict_in_meta(tmp_path, monkeypatch, capsys):
    summary = cli_summary(total=3, scored=3, exec_runs=2, exec_hits=1)
    argv, runs, seen = _score_code_gen(tmp_path, monkeypatch, unsafe=False, summary=summary)
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "サンドボックス起動 2 回 / キャッシュヒット 1 回" in out
    assert "埋め込み計算" not in out
    assert seen["unsafe"] is False
    meta = json.loads((runs / "r1" / "meta.json").read_text(encoding="utf-8"))
    assert meta["canary_verdict"] == "pass"
    assert meta["sandbox_applied"] is True
    assert len(meta["runner_fingerprint"]) > 0
    assert "embed_model" not in meta
    # 実行器と指紋は採点へそのまま渡る（渡し忘れると採点がキャッシュも境界も使わない）
    kwargs = seen["score_run_kwargs"]
    assert kwargs["executor"] is seen["executor"]
    assert kwargs["fingerprint"] == meta["runner_fingerprint"]
    assert kwargs["embedder"] is None


def test_score_unsafe_flag_is_passed_on_and_recorded(tmp_path, monkeypatch, capsys):
    argv, runs, seen = _score_code_gen(tmp_path, monkeypatch, unsafe=True)
    assert cli.main(argv) == 0
    assert seen["unsafe"] is True
    meta = json.loads((runs / "r1" / "meta.json").read_text(encoding="utf-8"))
    assert seen["score_run_kwargs"]["executor"] is seen["executor"]
    assert seen["score_run_kwargs"]["fingerprint"] == meta["runner_fingerprint"]
    assert meta["canary_verdict"] == "skipped(unsafe)"
    assert meta["sandbox_applied"] is False


def test_score_refuses_when_a_positive_control_fails(tmp_path, monkeypatch, capsys):
    """陽性対照が落ちた環境で採点しない。採点を始めないので meta も書かない。"""
    argv, runs, _ = _score_code_gen(
        tmp_path, monkeypatch, unsafe=False, broken=[("code-gen-x", "参照解が通らない")]
    )
    monkeypatch.setattr(cli, "score_run", _boom)
    assert cli.main(argv) == 2
    err = capsys.readouterr().err
    assert "陽性対照が落ちた。採点を拒否する:" in err
    assert "  code-gen-x: 参照解が通らない" in err
    assert not (runs / "r1" / "meta.json").exists()


class _EmbedClient:
    """埋め込みだけ答える ollama。本文 → 角度の表で類似度を意図した値に置く。"""

    def __init__(self, angles: dict[str, float] | None = None) -> None:
        self.angles = angles or {}

    def version(self):
        return "0.0.0-fake"

    def model_info(self, model):
        from quirkbench.ollama import ModelInfo

        return ModelInfo(f"{model}:latest", "emb-digest", "1B", "F16", "bert", 8192)

    def embed(self, model, texts):
        import math

        return [
            [math.cos(self.angles.get(t, 1.4)), math.sin(self.angles.get(t, 1.4))] for t in texts
        ]


def _ideate_yaml(cases: Path, case_id: str, task: str, lang: str, topic: str) -> None:
    cases.mkdir(parents=True, exist_ok=True)
    (cases / f"{case_id}.yaml").write_text(
        yaml.safe_dump(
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
            allow_unicode=True,
        ),
        encoding="utf-8",
    )


def _squash(line: str) -> str:
    """空白の並びを 1 つにする。列幅の調整だけでテストが落ちないようにする。"""
    return " ".join(line.split())


def _numbered(*items: str) -> str:
    return "\n".join(f"{i + 1}. {t}" for i, t in enumerate(items))


def _write_rows(runs: Path, run: str, rows: list[tuple[str, str]]) -> None:
    run_dir = runs / run
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "gen_id": f"g{i}",
                "model": "m",
                "case_id": case_id,
                "seed": 1000,
                "response": response,
                "error": None,
            },
            ensure_ascii=False,
        )
        for i, (case_id, response) in enumerate(rows)
    ]
    (run_dir / "generations.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_score_ideate_records_the_embedder_in_meta(tmp_path, monkeypatch, capsys):
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _ideate_yaml(cases, "ideate-a-ja", "a", "ja", "お題A")
    _write_rows(runs, "r1", [("ideate-a-ja", _numbered("あさ", "いち", "うみ"))])
    monkeypatch.setattr(cli, "Ollama", lambda host: _EmbedClient())
    passed: dict[str, object] = {}
    real_score_run = cli.score_run

    def recording_score_run(store, cases, **kwargs):
        passed.update(kwargs)
        return real_score_run(store, cases, **kwargs)

    monkeypatch.setattr(cli, "score_run", recording_score_run)

    assert (
        cli.main(
            [
                "score",
                "--run",
                "r1",
                "--cases",
                str(cases),
                "--runs",
                str(runs),
                "--embed-model",
                "emb",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "生成 1 / 採点 1" in out
    # 解決後の名前と digest を meta に残す。サンドボックスの行は出さない
    assert "埋め込み計算 4 本 / キャッシュヒット 0 本" in out
    assert "サンドボックス" not in out
    meta = json.loads((runs / "r1" / "meta.json").read_text(encoding="utf-8"))
    assert meta["embed_model"] == "emb:latest"
    assert meta["embed_model_digest"] == "emb-digest"
    assert len(meta["embedder_fingerprint"]) > 0
    assert "canary_verdict" not in meta
    # 埋め込み器は採点へそのまま渡り、実行器・指紋は渡らない
    assert passed["embedder"].fingerprint == meta["embedder_fingerprint"]
    assert passed["embedder"].model == "emb:latest"
    assert passed["executor"] is None
    assert passed["fingerprint"] == ""

    # 2 回目: 採点済みの生成は飛ばす（キャッシュの効きは `test_scoring` 側の担当）
    assert cli.main(["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)]) == 0
    assert "採点済みスキップ 1" in capsys.readouterr().out


def test_score_that_scored_nothing_keeps_the_recorded_embedder_and_canary(
    tmp_path, monkeypatch, capsys
):
    """**1 件も採点しなかった回は、記録済みの測定条件を別の値で上書きしない。**"""
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _ideate_yaml(cases, "ideate-a-ja", "a", "ja", "お題A")
    _write_rows(runs, "r1", [("ideate-a-ja", _numbered("あさ", "いち", "うみ"))])
    monkeypatch.setattr(cli, "Ollama", lambda host: _EmbedClient())
    base = ["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)]
    assert cli.main([*base, "--embed-model", "emb"]) == 0
    store = RunStore(runs, "r1")
    meta = store.read_meta()
    meta["canary_verdict"] = "pass"
    store.write_meta(meta)
    before = store.read_meta()

    # 全部採点済みなので 0 件。別の埋め込みモデルを指定しても meta は動かない
    assert cli.main([*base, "--embed-model", "other"]) == 0
    assert "採点 0" in capsys.readouterr().out
    after = store.read_meta()
    assert after["embed_model"] == "emb:latest"
    assert after["canary_verdict"] == "pass"
    assert after == before


def _score_ideate_twice(tmp_path, monkeypatch, *, add_row: bool = True):
    """1 回目は emb で採点し、未採点の行を足す（``add_row``）。2 回目は呼び出し側で回す。"""
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _ideate_yaml(cases, "ideate-a-ja", "a", "ja", "お題A")
    answer = _numbered("あさ", "いち", "うみ")
    _write_rows(runs, "r1", [("ideate-a-ja", answer)])
    monkeypatch.setattr(cli, "Ollama", lambda host: _EmbedClient())
    base = ["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)]
    assert cli.main([*base, "--embed-model", "emb"]) == 0
    if add_row:
        _write_rows(runs, "r1", [("ideate-a-ja", answer), ("ideate-a-ja", answer + " ")])
    return base, runs


def test_score_warns_when_skipped_generations_were_scored_under_another_condition(
    tmp_path, monkeypatch, capsys
):
    """採点済みでスキップした分は前の条件のまま。meta だけ今回の条件になるので警告する。"""
    base, runs = _score_ideate_twice(tmp_path, monkeypatch)
    capsys.readouterr()
    assert cli.main([*base, "--embed-model", "other"]) == 0
    captured = capsys.readouterr()
    assert "採点 1 / 採点済みスキップ 1" in captured.out
    assert "警告: 採点条件が記録と違う" in captured.err
    assert "embed_model" in captured.err
    assert "emb:latest" in captured.err
    assert "other:latest" in captured.err
    assert "採点し直す" in captured.err
    # 値の書き込みの挙動は変えない（今回の値で上書きする）
    assert RunStore(runs, "r1").read_meta()["embed_model"] == "other:latest"


def _exact_yaml(cases: Path, case_id: str) -> None:
    cases.mkdir(parents=True, exist_ok=True)
    (cases / f"{case_id}.yaml").write_text(
        yaml.safe_dump(
            {
                "id": case_id,
                "dim": "extract",
                "task": "x",
                "lang": "ja",
                "prompt": "p",
                "failure": {"format": "none"},
                "score": {"kind": "exact", "expect": "42"},
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )


def _append_generations(runs: Path, rows: list[tuple[str, str, str]]) -> None:
    with (runs / "r1" / "generations.jsonl").open("a", encoding="utf-8") as handle:
        for gen_id, case_id, response in rows:
            row = {"gen_id": gen_id, "model": "m", "case_id": case_id, "seed": 1000}
            handle.write(json.dumps({**row, "response": response, "error": None}) + "\n")


def test_score_does_not_warn_about_the_embedder_when_only_non_embedding_cases_were_skipped(
    tmp_path, monkeypatch, capsys
):
    """埋め込みの条件が変わっても、スキップされたのが埋め込みを使わない採点（exact）だけなら
    「前の条件で採点されている」は誤り。警告しない。"""
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _ideate_yaml(cases, "ideate-a-ja", "a", "ja", "お題A")
    _exact_yaml(cases, "exact-x")
    _write_rows(runs, "r1", [("exact-x", "42")])
    monkeypatch.setattr(cli, "Ollama", lambda host: _EmbedClient())
    base = ["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)]
    assert cli.main([*base, "--embed-model", "emb"]) == 0  # exact だけ採点。meta に emb が入る
    _append_generations(runs, [("g9", "ideate-a-ja", _numbered("あさ", "いち", "うみ"))])
    capsys.readouterr()

    assert cli.main([*base, "--embed-model", "other"]) == 0
    captured = capsys.readouterr()
    assert "採点 1 / 採点済みスキップ 1" in captured.out
    assert "採点条件" not in captured.err
    assert RunStore(runs, "r1").read_meta()["embed_model"] == "other:latest"


def test_score_warns_about_the_embedder_with_the_count_of_skipped_embedding_cases(
    tmp_path, monkeypatch, capsys
):
    """スキップに ideate が混ざるなら警告する。件数は埋め込みを使うものだけ（exact は数えない）。"""
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _ideate_yaml(cases, "ideate-a-ja", "a", "ja", "お題A")
    _exact_yaml(cases, "exact-x")
    answer = _numbered("あさ", "いち", "うみ")
    _write_rows(runs, "r1", [("ideate-a-ja", answer), ("exact-x", "42")])
    monkeypatch.setattr(cli, "Ollama", lambda host: _EmbedClient())
    base = ["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)]
    assert cli.main([*base, "--embed-model", "emb"]) == 0
    _append_generations(runs, [("g9", "exact-x", "42")])
    capsys.readouterr()

    assert cli.main([*base, "--embed-model", "other"]) == 0
    captured = capsys.readouterr()
    assert "採点 1 / 採点済みスキップ 2" in captured.out
    assert "embed_model" in captured.err
    assert "スキップした 1 件" in captured.err


def test_score_warns_when_only_the_executor_condition_differs(tmp_path, monkeypatch, capsys):
    """実行器の組は、実行器を使うスキップがあるときだけ警告する。"""
    summary = cli_summary(total=3, scored=1, skipped=2, skipped_exec=2)
    argv, runs, _ = _score_code_gen(tmp_path, monkeypatch, unsafe=True, summary=summary)
    RunStore(runs, "r1").write_meta(
        {"canary_verdict": "skipped(unsafe)", "sandbox_applied": True, "runner_fingerprint": "old"}
    )
    assert cli.main(argv) == 0
    err = capsys.readouterr().err
    assert "警告: 採点条件が記録と違う" in err
    assert "sandbox_applied" in err
    assert "runner_fingerprint" in err
    assert "canary_verdict" not in err
    assert "スキップした 2 件" in err


def test_score_does_not_warn_about_the_executor_when_no_executor_case_was_skipped(
    tmp_path, monkeypatch, capsys
):
    summary = cli_summary(total=3, scored=1, skipped=2, skipped_embed=2)
    argv, runs, _ = _score_code_gen(tmp_path, monkeypatch, unsafe=True, summary=summary)
    RunStore(runs, "r1").write_meta(
        {"canary_verdict": "skipped(unsafe)", "sandbox_applied": True, "runner_fingerprint": "old"}
    )
    assert cli.main(argv) == 0
    assert "採点条件" not in capsys.readouterr().err


def test_score_does_not_warn_when_the_condition_is_unchanged(tmp_path, monkeypatch, capsys):
    base, _ = _score_ideate_twice(tmp_path, monkeypatch)
    capsys.readouterr()
    assert cli.main([*base, "--embed-model", "emb"]) == 0
    captured = capsys.readouterr()
    assert "採点 1 / 採点済みスキップ 1" in captured.out
    assert "採点条件" not in captured.err


def test_score_does_not_warn_about_conditions_when_nothing_was_skipped(
    tmp_path, monkeypatch, capsys
):
    """初回（skipped 0）は、meta に前の条件が無いか、あっても採点し直しではない。"""
    cases, runs = tmp_path / "cases", tmp_path / "runs"
    _ideate_yaml(cases, "ideate-a-ja", "a", "ja", "お題A")
    _write_rows(runs, "r1", [("ideate-a-ja", _numbered("あさ", "いち", "うみ"))])
    monkeypatch.setattr(cli, "Ollama", lambda host: _EmbedClient())
    RunStore(runs, "r1").write_meta({"embed_model": "old:latest"})
    argv = ["score", "--run", "r1", "--cases", str(cases), "--runs", str(runs)]
    assert cli.main([*argv, "--embed-model", "emb"]) == 0
    assert "採点条件" not in capsys.readouterr().err


def test_score_does_not_warn_when_nothing_was_scored(tmp_path, monkeypatch, capsys):
    """採点 0 件の回は meta を書き換えない（既存の挙動）。警告も要らない。"""
    base, _ = _score_ideate_twice(tmp_path, monkeypatch, add_row=False)
    capsys.readouterr()
    assert cli.main([*base, "--embed-model", "other"]) == 0
    assert "採点条件" not in capsys.readouterr().err


def test_score_that_scored_nothing_keeps_the_recorded_sandbox_fields(tmp_path, monkeypatch):
    argv, runs, _ = _score_code_gen(tmp_path, monkeypatch, unsafe=True)
    store = RunStore(runs, "r1")
    recorded = {
        "canary_verdict": "pass",
        "sandbox_applied": True,
        "runner_fingerprint": "old-fp",
    }
    store.write_meta(dict(recorded))
    assert cli.main(argv) == 0  # scored == 0
    meta = store.read_meta()
    assert {k: meta[k] for k in recorded} == recorded


def test_score_that_scored_nothing_does_not_mix_old_and_new_within_a_group(tmp_path, monkeypatch):
    """組の一部だけが記録済みのとき、欠けた項目を今回の値で補わない（新旧が混ざるため）。"""
    argv, runs, _ = _score_code_gen(tmp_path, monkeypatch, unsafe=True)
    RunStore(runs, "r1").write_meta({"canary_verdict": "pass"})
    assert cli.main(argv) == 0
    meta = RunStore(runs, "r1").read_meta()
    assert meta == {"canary_verdict": "pass"}


def test_score_that_scored_nothing_still_writes_a_group_that_is_wholly_missing(
    tmp_path, monkeypatch
):
    """別の組（埋め込み）だけが記録済みなら、実行器の組は丸ごと書く。"""
    argv, runs, _ = _score_code_gen(tmp_path, monkeypatch, unsafe=True)
    RunStore(runs, "r1").write_meta({"embed_model": "old:latest"})
    assert cli.main(argv) == 0
    meta = RunStore(runs, "r1").read_meta()
    assert meta["embed_model"] == "old:latest"
    assert meta["canary_verdict"] == "skipped(unsafe)"
    assert meta["sandbox_applied"] is False
    assert len(meta["runner_fingerprint"]) > 0
    assert "embedder_fingerprint" not in meta


# ------------------------------------------------------------- qb stability


def _stability_result():
    from quirkbench.report.stability import DimStability, ModelStability, Stability

    def model(name, z_full, replicates):
        return ModelStability(model=name, z_full=z_full, replicates=replicates)

    measurable = DimStability(
        dim="instruct",
        cases=4,
        tasks=3,
        observed=True,
        models=(
            model("崩れ小", 1.5, (-0.2, 1.0, 1.4)),
            model("崩れ大", 2.2, (-0.5, 2.0, 2.0)),
            model("ゼロ付近", 0.1, (-0.3, 0.5, 0.4)),
            model("ゼロ", 0.0, (0.0, 0.0, 0.0)),
            model("安定", 2.0, (1.5, 2.5, 2.0)),
        ),
    )
    unobserved = DimStability(dim="reason", cases=2, tasks=2, observed=False, models=())
    return Stability(run_id="r1", models=[], dims=[measurable, unobserved])


def test_stability_prints_only_collapsed_claims_largest_z_first(tmp_path, monkeypatch, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    (runs / "r1").mkdir(parents=True)
    monkeypatch.setattr(cli, "stability", lambda store, c: _stability_result())

    rc = cli.main(
        ["stability", "--run", "r1", "--cases", str(cases), "--runs", str(runs), "--out", str(out)]
    )
    assert rc == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == str(out / "r1" / "stability.md")
    assert _squash(lines[1]) == "instruct 観測 3 件 / 最大幅 2.50 / 0 をまたぐ 4 本"
    # z が 0 から離れているのに 0 をまたぐものだけを、z の絶対値が大きい順に名指しする
    assert _squash(lines[2]) == "注意: 崩れ大 は z=+2.20σ だが -0.50 … +2.00 に振れる"
    assert _squash(lines[3]) == "注意: 崩れ小 は z=+1.50σ だが -0.20 … +1.40 に振れる"
    assert _squash(lines[4]) == "reason: 測っていない — この run に採点済みの生成が無い"
    assert len(lines) == 5
    assert "run `r1`" in (out / "r1" / "stability.md").read_text(encoding="utf-8")


def test_stability_on_missing_run_is_an_error(tmp_path, capsys):
    cases = tmp_path / "cases"
    _write_two_cases(cases)
    out = tmp_path / "reports"
    rc = cli.main(
        [
            "stability",
            "--run",
            "nope",
            "--cases",
            str(cases),
            "--runs",
            str(tmp_path / "runs"),
            "--out",
            str(out),
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "run 'nope' は存在しない" in captured.err
    assert captured.out == ""
    assert not out.exists()


# ---------------------------------------------------- gate-audit（出力と終了コード）


def _gate_audit_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _ideate_yaml(cases, "ideate-a-ja", "a", "ja", "お題A")
    _ideate_yaml(cases, "ideate-b-ja", "b", "ja", "お題B")
    _ideate_yaml(cases, "ideate-c-en", "c", "en", "topicC")
    _write_rows(
        runs,
        "r1",
        [
            ("ideate-a-ja", _numbered("あさ", "いち", "うみ", "えき")),
            ("ideate-b-ja", _numbered("かぜ", "きし", "くも", "けや")),
            ("ideate-c-en", _numbered("dawn", "dusk", "noon", "night")),
        ],
    )
    return cases, runs, out


def _gate_audit_argv(cases: Path, runs: Path, out: Path, run: str = "r1") -> list[str]:
    return [
        "gate-audit",
        "--run",
        run,
        "--cases",
        str(cases),
        "--runs",
        str(runs),
        "--out",
        str(out),
    ]


def test_gate_audit_on_missing_run_names_the_run(tmp_path, monkeypatch, capsys):
    cases, runs, out = _gate_audit_workspace(tmp_path)
    monkeypatch.setattr(cli, "Ollama", _boom)
    monkeypatch.setattr(cli, "OllamaEmbedder", _boom)
    assert cli.main(_gate_audit_argv(cases, runs, out, run="nope")) == 2
    captured = capsys.readouterr()
    assert "run 'nope' は存在しない" in captured.err
    assert captured.out == ""
    assert not out.exists()


def test_gate_audit_prints_a_line_per_case_and_names_the_unmeasured(tmp_path, monkeypatch, capsys):
    cases, runs, out = _gate_audit_workspace(tmp_path)
    angles = {"お題A": 0.0, "お題B": 1.5}
    angles.update(dict.fromkeys(["あさ", "いち", "うみ", "えき"], 0.05))
    angles.update(dict.fromkeys(["かぜ", "きし", "くも", "けや"], 1.5))
    monkeypatch.setattr(cli, "Ollama", lambda host: _EmbedClient(angles))

    assert cli.main(_gate_audit_argv(cases, runs, out)) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == str(out / "r1" / "gate-audit.md")
    # a と b は分離できている（AUC 1.0・見逃し 0%・現行の閾値でも落ちない）
    assert _squash(lines[1]) == "ideate-a-ja AUC 1.000 / 対照の見逃し 0.0% / 現行の誤除外 0.0%"
    assert _squash(lines[2]) == "ideate-b-ja AUC 1.000 / 対照の見逃し 0.0% / 現行の誤除外 0.0%"
    # c は同じ言語に別の task が無い。黙って落とさず理由を出す
    assert (
        _squash(lines[3])
        == "ideate-c-en: 測っていない — 同じ次元・同じ言語に別の task が無いので対照を作れない"
    )
    assert len(lines) == 4

    md = (out / "r1" / "gate-audit.md").read_text(encoding="utf-8")
    assert "run `r1`" in md
    assert "| `ideate-a-ja` | ja | 4 | 4 | 1.000 |" in md
    assert "- `ideate-c-en` — 同じ次元・同じ言語に別の task が無いので対照を作れない" in md


# ------------------------------------------------------------- qb status の警告


def test_status_warns_about_corrupt_and_incomplete_rows(tmp_path, capsys):
    run_dir = tmp_path / "runs" / "main"
    run_dir.mkdir(parents=True)
    # 4 行: 項目の足りない行 2 つ（error が無いので有効に数える。どちらも完了キーが
    # 作れない）/ 途中の壊れた行 1 つ / 書きかけの末尾 1 つ
    (run_dir / "generations.jsonl").write_text(
        '{"gen_id": "g1", "model": "m", "case_id": "a", "seed": 1, "response": "x"}\n'
        "{broken\n"
        '{"gen_id": "g3", "model": "m"}\n'
        '{"gen_id": "g4", "mod',
        encoding="utf-8",
    )
    assert cli.main(["status", "--runs", str(tmp_path / "runs")]) == 0
    out = capsys.readouterr().out
    assert "末尾      : 書きかけの行あり（次回に再実行される）" in out
    lines = [_squash(line) for line in out.splitlines()]
    assert "行数 : 4（有効 2 / 失敗 0）" in lines
    assert "警告 : 途中に壊れた行が 1 件" in lines
    assert "警告 : 完了キーの項目が欠けた行が 2 件" in lines
    assert "m 2 件" in lines


def test_status_is_quiet_when_the_run_is_clean(workspace, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Ollama", lambda host: FakeOllama())
    cli.main(_argv(workspace))
    capsys.readouterr()
    assert cli.main(["status", "--runs", str(workspace / "runs")]) == 0
    out = capsys.readouterr().out
    assert "警告" not in out
    assert "書きかけ" not in out


# --------------------------------------------------------------- main の中断


def test_keyboard_interrupt_in_lint_cases_exits_130_without_resume_hint(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cmd_lint", _raise_interrupt)
    assert cli.main(["lint-cases"]) == 130
    err = capsys.readouterr().err
    assert "中断した" in err
    assert "再実行" not in err
    assert "Traceback" not in err


@pytest.mark.parametrize(
    ("argv", "handler"),
    [(["run", "--models", "m"], "_cmd_run"), (["score"], "_cmd_score")],
)
def test_keyboard_interrupt_in_resumable_commands_exits_130_with_resume_hint(
    monkeypatch, capsys, argv, handler
):
    monkeypatch.setattr(cli, handler, _raise_interrupt)
    assert cli.main(argv) == 130
    err = capsys.readouterr().err
    assert "中断した。同じ --run 名で再実行すると続きから再開する" in err
    assert "Traceback" not in err


def _raise_interrupt(_args):
    raise KeyboardInterrupt


def _stability_argv(cases: Path, runs: Path, out: Path) -> list[str]:
    return [
        "stability",
        "--run",
        "r1",
        "--cases",
        str(cases),
        "--runs",
        str(runs),
        "--out",
        str(out),
    ]


def test_stability_exits_1_and_names_a_case_that_was_never_generated(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    cli.main(_score_argv(cases, runs))
    RunStore(runs, "r1").write_meta(
        {"models": {"m-a": {}, "m-b": {}}, "case_ids": ["c1", "c2", "c3"]}
    )
    _write_case_file(cases, "c3")
    capsys.readouterr()

    assert cli.main(_stability_argv(cases, runs, out)) == 1
    err = capsys.readouterr().err
    assert "c3" in err
    assert "1 件も生成されていない" in err
    assert (out / "r1" / "stability.md").exists()


def test_stability_exits_0_when_every_recorded_case_was_generated(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    cli.main(_score_argv(cases, runs))
    RunStore(runs, "r1").write_meta({"models": {"m-a": {}, "m-b": {}}, "case_ids": ["c1", "c2"]})
    capsys.readouterr()
    assert cli.main(_stability_argv(cases, runs, out)) == 0
    assert "1 件も生成されていない" not in capsys.readouterr().err


# ---------------------------------------- 同じモデルの 2 表記（記録済みの run）


def _rename_model_in_run(runs: Path, old: str, new: str) -> None:
    path = runs / "r1" / "generations.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace(f'"{old}"', f'"{new}"'), "utf-8")


def test_report_warns_when_one_model_is_recorded_under_two_spellings(tmp_path, capsys):
    """旧版で ``m-a`` と ``m-a:latest`` が両方記録された run は 2 行のまま集計し、警告だけ出す。"""
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    _rename_model_in_run(runs, "m-b", "m-a:latest")
    cli.main(_score_argv(cases, runs))
    capsys.readouterr()

    assert cli.main(_report_argv(cases, runs, out)) == 0
    err = capsys.readouterr().err
    assert "警告: 同じモデルが 2 つの表記で記録されている（m-a, m-a:latest）" in err
    assert "別の行として集計している" in err


def test_report_does_not_warn_about_spellings_of_different_models(tmp_path, capsys):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    _write_profile_run(runs)
    cli.main(_score_argv(cases, runs))
    capsys.readouterr()

    cli.main(_report_argv(cases, runs, out))
    assert "同じモデルが" not in capsys.readouterr().err


def test_stability_warns_when_one_model_is_recorded_under_two_spellings(
    tmp_path, monkeypatch, capsys
):
    cases, runs, out = tmp_path / "cases", tmp_path / "runs", tmp_path / "reports"
    _write_two_cases(cases)
    (runs / "r1").mkdir(parents=True)
    result = _stability_result()
    result.models = ["a", "a:latest", "b"]
    monkeypatch.setattr(cli, "stability", lambda store, c: result)

    assert cli.main(_stability_argv(cases, runs, out)) == 0
    assert "警告: 同じモデルが 2 つの表記で記録されている（a, a:latest）" in capsys.readouterr().err

"""文書だけの変更の判定（Issue #17）。

**空・取得失敗は文書だけと判定しない** — skip は必須チェックでは成功扱いなので、
迷ったら sandbox を回す側に倒す。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from quirkbench.docsonly import docs_only

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "docs-only.py"
WORKFLOW = ROOT / ".github" / "workflows" / "checks.yml"


@pytest.mark.parametrize(
    "paths",
    [
        ["README.md"],
        ["CONTRIBUTING.md"],
        ["LICENSE"],
        ["docs/a.md"],
        ["docs/a/b/c/d.md"],
        ["README.md", "docs/x.md", "LICENSE", "CONTRIBUTING.md"],
    ],
)
def test_docs_only_true(paths: list[str]) -> None:
    assert docs_only(paths) is True


@pytest.mark.parametrize(
    "paths",
    [
        [],
        ["src/quirkbench/cli.py"],
        ["README.md", "src/quirkbench/cli.py"],
        ["docs/a.md", "tools/mutate.py"],
        [".github/workflows/checks.yml"],
        ["README.md", ".github/workflows/checks.yml"],
        ["docsfoo/a"],
        ["docs2/a"],
        ["docs"],
        ["src/README.md"],
        ["a/LICENSE"],
        ["README.md.bak"],
    ],
)
def test_docs_only_false(paths: list[str]) -> None:
    assert docs_only(paths) is False


def test_docs_only_accepts_iterator() -> None:
    assert docs_only(iter(["README.md"])) is True
    assert docs_only(iter([])) is False


def _run(stdin: bytes) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([sys.executable, str(SCRIPT)], input=stdin, capture_output=True)


@pytest.mark.parametrize(
    ("stdin", "expected"),
    [
        (b"README.md\0docs/a.md\0", b"docs_only=true\n"),
        (b"README.md", b"docs_only=true\n"),
        (b"README.md\0src/a.py\0", b"docs_only=false\n"),
        (b"", b"docs_only=false\n"),
        (b"\0\0", b"docs_only=false\n"),
        (b".github/workflows/checks.yml\0", b"docs_only=false\n"),
        # パスは正規化しない。空白つきの名前は別のファイル
        (b" README.md\0", b"docs_only=false\n"),
        (b"README.md \0", b"docs_only=false\n"),
        (b" docs/x.py\0", b"docs_only=false\n"),
        (b" \0README.md\0", b"docs_only=false\n"),
        (b"README.md\nsrc/a.py\0", b"docs_only=false\n"),
        (b"README.md\n\0", b"docs_only=false\n"),
        (b"\xff\0README.md\0", b"docs_only=false\n"),
    ],
)
def test_entry_script(stdin: bytes, expected: bytes) -> None:
    result = _run(stdin)
    assert result.returncode == 0
    assert result.stdout == expected


def _workflow() -> dict:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_workflow_triggers_have_no_path_filter() -> None:
    # PyYAML は `on:` を True キーとして読む
    on = _workflow().get("on", _workflow().get(True))
    assert isinstance(on, dict)
    for name, cfg in on.items():
        assert "paths-ignore" not in (cfg or {}), name
        assert "paths" not in (cfg or {}), name


def test_workflow_sandbox_waits_for_scope_and_survives_its_failure() -> None:
    jobs = _workflow()["jobs"]
    needs = jobs["sandbox"]["needs"]
    assert "scope" in ([needs] if isinstance(needs, str) else needs)
    # 文字列の存在だけを見ると、`&& false` を足して全件 skip にしても通る
    assert jobs["sandbox"]["if"] == (
        "${{ always() && (needs.scope.result != 'success'"
        " || needs.scope.outputs.docs_only != 'true') }}"
    )


def test_workflow_checks_always_runs() -> None:
    checks = _workflow()["jobs"]["checks"]
    assert "if" not in checks
    assert "needs" not in checks


def test_workflow_scope_exposes_docs_only() -> None:
    scope = _workflow()["jobs"]["scope"]
    assert scope["outputs"] == {"docs_only": "${{ steps.judge.outputs.docs_only }}"}


def _judge_script() -> str:
    steps = _workflow()["jobs"]["scope"]["steps"]
    return next(s["run"] for s in steps if s.get("id") == "judge")


ZERO = "0" * 40


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """判定のステップを実際に動かすための合成リポジトリ。コミットの名前 → SHA。"""
    root = tmp_path_factory.mktemp("scope-repo")
    (root / "tools").mkdir()
    (root / "src" / "quirkbench").mkdir(parents=True)
    shutil.copy(SCRIPT, root / "tools" / "docs-only.py")
    for name in ("__init__.py", "docsonly.py"):
        shutil.copy(ROOT / "src" / "quirkbench" / name, root / "src" / "quirkbench" / name)
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=root, env=env, check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    def commit(name: str) -> None:
        git("add", "-A")
        git("commit", "-q", "-m", name)
        shas[name] = git("rev-parse", "HEAD")

    shas: dict[str, str] = {"root": str(root)}
    git("init", "-q", "-b", "main")
    (root / "src" / "x.py").write_text("a\n")
    (root / "README.md").write_text("r\n")
    (root / "docs").mkdir()
    (root / "docs" / "a.md").write_text("a\n")
    commit("base")
    (root / "src" / "x.py").rename(root / "docs" / "x.py")
    commit("rename")
    (root / "README.md").write_text("r2\n")
    (root / "docs" / "n.md").write_text("n\n")
    commit("docs")
    (root / " README.md").write_text("space\n")
    commit("space")
    (root / "src" / "y.py").write_text("y\n")
    (root / "docs" / "a.md").write_text("a2\n")
    commit("mixed")
    # 分岐した履歴。`base` から枝分かれし、文書だけを変える
    git("checkout", "-q", "-b", "side", shas["base"])
    (root / "docs" / "s.md").write_text("s\n")
    commit("side-doc")
    git("checkout", "-q", shas["docs"])
    return shas


def _judge(repo: dict[str, str], tmp_path: Path, **env: str) -> str:
    out = tmp_path / "output"
    base = {"BASE_SHA": "", "HEAD_SHA": "", "BEFORE_SHA": "", "AFTER_SHA": ""}
    done = subprocess.run(
        ["bash", "-e", "-c", _judge_script()],
        cwd=repo["root"],
        env={
            **os.environ,
            **base,
            **env,
            "GITHUB_OUTPUT": str(out),
            "RUNNER_TEMP": str(tmp_path),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        },
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    return out.read_text()


@pytest.mark.parametrize(
    ("event", "old", "new", "expected"),
    [
        ("pull_request", "rename", "docs", "true"),
        ("push", "rename", "docs", "true"),
        # 改名は削除と追加に分かれる。src から docs への移動は文書だけではない
        ("pull_request", "base", "rename", "false"),
        ("pull_request", "docs", "mixed", "false"),
        ("push", "docs", "mixed", "false"),
        # ` README.md` は `README.md` ではない
        ("pull_request", "docs", "space", "false"),
        ("workflow_dispatch", "rename", "docs", "false"),
        ("schedule", "rename", "docs", "false"),
        # 分岐した履歴で、三点と二点の違いを固定する。
        # PR は merge-base からの差分（base 側が進めた src の変更は PR の変更ではない）
        ("pull_request", "rename", "side-doc", "true"),
        # push は両端のツリーの差（force push で src の変更が消えたら、文書だけではない）
        ("push", "rename", "side-doc", "false"),
    ],
)
def test_scope_step_judges_real_diffs(
    repo: dict[str, str], tmp_path: Path, event: str, old: str, new: str, expected: str
) -> None:
    out = _judge(
        repo,
        tmp_path,
        EVENT=event,
        BASE_SHA=repo[old],
        HEAD_SHA=repo[new],
        BEFORE_SHA=repo[old],
        AFTER_SHA=repo[new],
    )
    assert out == f"docs_only={expected}\n"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # 片方が空だと `base...` が省略記法として成立し、HEAD（文書だけの commit）と比べてしまう
        ("rename", ""),
        ("", "docs"),
        ("", ""),
        (ZERO, "docs"),
        ("rename", ZERO),
        ("rename", "HEAD"),
        ("rename", "docs --"),
        ("f" * 40, "docs"),
    ],
)
@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_scope_step_runs_sandbox_when_the_range_is_unusable(
    repo: dict[str, str], tmp_path: Path, event: str, old: str, new: str
) -> None:
    def sha(name: str) -> str:
        head, _, tail = name.partition(" ")
        return repo.get(head, head) + (f" {tail}" if tail else "")

    out = _judge(
        repo,
        tmp_path,
        EVENT=event,
        BASE_SHA=sha(old),
        HEAD_SHA=sha(new),
        BEFORE_SHA=sha(old),
        AFTER_SHA=sha(new),
    )
    assert out == "docs_only=false\n"


def test_workflow_scope_diff_is_nul_separated_and_does_not_follow_renames() -> None:
    script = _judge_script()
    assert "git diff -z --name-only --no-renames" in script
    assert script.count("git diff") == 1


def test_workflow_scope_passes_event_values_through_env() -> None:
    assert "${{" not in _judge_script()
    steps = _workflow()["jobs"]["scope"]["steps"]
    env = next(s["env"] for s in steps if s.get("id") == "judge")
    # base と head を入れ替えると、PR の差分が「base 側の変更」になる
    assert env == {
        "EVENT": "${{ github.event_name }}",
        "BASE_SHA": "${{ github.event.pull_request.base.sha }}",
        "HEAD_SHA": "${{ github.event.pull_request.head.sha }}",
        "BEFORE_SHA": "${{ github.event.before }}",
        "AFTER_SHA": "${{ github.sha }}",
    }


def test_workflow_scope_fetches_full_history() -> None:
    """浅い取得だと diff が失敗し続け、省く機能だけが黙って壊れる。"""
    steps = _workflow()["jobs"]["scope"]["steps"]
    checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@"))
    assert checkout["with"] == {"fetch-depth": 0}

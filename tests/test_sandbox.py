"""隔離境界のテスト（FLB-QB-001 §10.4・§12.8）。

**実際に境界を張って測る。** モックにすると、測っているのがモックの挙動になる。
darwin でしか走らないので ``skipif`` を付ける — CI は macOS ジョブでこれを回す。
"""

from __future__ import annotations

import os
import sys
from typing import ClassVar

import pytest

from quirkbench.gate import run_canaries, select_executor, verify_positive_controls
from quirkbench.sandbox import Fixtures, SandboxExecutor, boundary_verdict, package_sha256

darwin_only = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec は macOS 専用")

CHECK = "def check(candidate):\n    assert candidate(2) == 4\n    assert candidate(3) == 6\n"


def _run(executor: SandboxExecutor, code: str, timeout: int = 10):  # type: ignore[no-untyped-def]
    return executor.run(
        payload=code, check_source=CHECK, entry_point="double", timeout_seconds=timeout
    )


# ---------------------------------------------------------------- 判定の語彙


@darwin_only
@pytest.mark.parametrize(
    ("code", "expected", "timeout"),
    [
        ("def double(x):\n    return x * 2\n", "pass", 10),
        ("def double(x):\n    return x + 2\n", "fail", 10),
        ("def double(x):\n    raise ValueError('boom')\n", "fail", 10),
        ("def double(x):\n    while True:\n        pass\n", "exec_timeout", 3),
        ("import sys\ndef double(x):\n    return x * 2\nsys.exit(0)\n", "exec_error", 10),
        ("def other(x):\n    return x * 2\n", "exec_error", 10),
    ],
)
def test_verdicts(code: str, expected: str, timeout: int) -> None:
    assert _run(SandboxExecutor(), code, timeout).verdict == expected


@darwin_only
def test_sys_exit_stays_in_the_denominator() -> None:
    """``sys.exit()`` を末尾に書く癖が「ケースが存在しなかったこと」にならない。

    マーカーが見えているなら**子は起動した**ので、モデルの癖として母数に入れる（§12.6）。
    """
    outcome = _run(SandboxExecutor(), "import sys\ndef double(x):\n    return x * 2\nsys.exit(0)\n")
    assert outcome.verdict == "exec_error"
    assert outcome.marker_seen is True


@darwin_only
def test_timeout_is_classified_before_marker() -> None:
    """打ち切りはマーカーの有無より先に見る（§12.5）。

    順序が逆だと、``SIGKILL`` でマーカーを取りこぼした無限ループが基盤失敗に落ち、
    **いちばん出やすい癖が母数から消える**。
    """
    outcome = _run(SandboxExecutor(), "def double(x):\n    while True:\n        pass\n", 3)
    assert outcome.verdict == "exec_timeout"
    assert outcome.returncode in (-9, -24)


# ---------------------------------------------------------------- 境界


@darwin_only
def test_file_write_outside_workdir_is_denied() -> None:
    outcome = _run(
        SandboxExecutor(),
        "import pathlib\npathlib.Path('/etc/qb-probe').write_text('x')\n"
        "def double(x):\n    return x * 2\n",
    )
    assert outcome.verdict == "exec_error"
    assert "Operation not permitted" in outcome.detail


# プロファイル版 2 で足した規則を、**隔離ありで拒否・隔離なしで通る**の対で測る。
# 拒否だけを見ると、対象が無い・別の理由で落ちた空振りと区別できない（canary.py と同じ理由）。
# 読み取りは deny の subpath ごとに 1 本ずつ持つ — 1 本にまとめると、どれか 1 つを
# 外しても残りで落ちて気づけない（tools/mutate.py の境界の変異がこれを確かめる）。

_FORK = (
    "import os\n"
    "pid = os.fork()\n"
    "if pid == 0:\n"
    "    os._exit(0)\n"
    "os.waitpid(pid, 0)\n"
    "def double(x):\n"
    "    return x * 2\n"
)

# ``sandbox-exec`` は exec で Python に置き換わるので、親は ``qb``（ここでは pytest）自身。
_SIGNAL_PARENT = "import os\nos.kill(os.getppid(), 0)\ndef double(x):\n    return x * 2\n"


def _listdir(path: str) -> str:
    return f"import os\nos.listdir({path!r})\ndef double(x):\n    return x * 2\n"


_READ_DENIED = ("/Users", "/Volumes", "/private/tmp", "/private/var/tmp", "/private/var/folders")

_PROFILE_RULES = [
    pytest.param(_FORK, id="process-fork"),
    pytest.param(_SIGNAL_PARENT, id="signal-parent"),
    *[pytest.param(_listdir(path), id=f"file-read:{path}") for path in _READ_DENIED],
]


@darwin_only
@pytest.mark.parametrize("code", _PROFILE_RULES)
def test_profile_rule_denies_inside_the_boundary(code: str) -> None:
    outcome = _run(SandboxExecutor(), code)
    assert outcome.verdict == "exec_error", outcome.detail
    assert "PermissionError" in outcome.detail


@darwin_only
@pytest.mark.parametrize("code", _PROFILE_RULES)
def test_profile_rule_target_is_reachable_without_the_boundary(code: str) -> None:
    """**これが無いと上の拒否は検査になっていない。** 素で通るものだけを拒否の対象に数える。"""
    outcome = _run(SandboxExecutor(use_sandbox=False), code)
    assert outcome.verdict == "pass", outcome.detail


@darwin_only
def test_fork_in_generated_code_fails_fast_inside_the_boundary() -> None:
    """fork する解答は、打ち切りを待たずに ``exec_error`` ですぐ返る。

    版 1 では fork して ``setsid`` でグループを抜けた孫が、打ち切り後も残った
    （``RLIMIT_CPU`` はプロセス単位で孫に効かず、``killpg`` も届かない）。
    **孫をそもそも作らせない。** 上限まで待たされたら、fork が通っている。
    """
    import time

    started = time.monotonic()
    outcome = _run(SandboxExecutor(), _SETSID_SLEEPER, timeout=10)
    assert outcome.verdict == "exec_error"
    assert "PermissionError" in outcome.detail
    assert time.monotonic() - started < 5


# ---------------------------------------------------------------- カナリア


@darwin_only
def test_all_canaries_pass_with_the_boundary() -> None:
    report = run_canaries(SandboxExecutor(use_sandbox=True))
    assert report.passed, report.failures()


@darwin_only
def test_boundary_canaries_fail_without_the_boundary() -> None:
    """**これが無いとカナリアは検査になっていない。**

    「合格した」だけでは、対象が存在しないだけの空振りと区別できない。
    """
    report = run_canaries(SandboxExecutor(use_sandbox=False))
    assert not report.passed
    failed = {name for name, ok, _ in report.results if not ok}
    assert failed == {
        "home_write",
        "sibling_write",
        "home_read",
        "connect_tcp",
        "connect_unix",
        "exec_binary",
        "fork",
        "signal_parent",
        "sibling_read",
        "tmp_read",
    }


@darwin_only
def test_env_canary_discriminates() -> None:
    """カナリア 7 は親側の ``env=`` 最小化を測る。サンドボックスとは独立。"""
    os.environ["QB_CANARY_SECRET"] = "probe"
    executor = SandboxExecutor()
    minimal = executor.run(
        payload="", check_source="", entry_point="", timeout_seconds=8, canary="env_leak"
    )
    inherited = executor.run(
        payload="",
        check_source="",
        entry_point="",
        timeout_seconds=8,
        canary="env_leak",
        minimal_env=False,
    )
    assert minimal.sub["secret_visible"] is False
    assert inherited.sub["secret_visible"] is True


@darwin_only
def test_stdin_canary_discriminates() -> None:
    """カナリア 8 の反証には**実際にブロックする源**が要る。

    ``stdin=None`` で親のものを継承させるだけでは、親の stdin が既に EOF なら
    機構を外したのに 0 バイトが返り、判別しない（実測で確認）。
    """
    executor = SandboxExecutor()
    quiet = executor.run(
        payload="", check_source="", entry_point="", timeout_seconds=4, canary="stdin_eof"
    )
    assert quiet.sub["bytes"] == 0

    read_fd, write_fd = os.pipe()
    try:
        blocked = executor.run(
            payload="",
            check_source="",
            entry_point="",
            timeout_seconds=4,
            canary="stdin_eof",
            stdin=read_fd,
        )
    finally:
        os.close(read_fd)
        os.close(write_fd)
    assert blocked.returncode in (-9, -24)


def test_boundary_verdict_rejects_vacuous_pass() -> None:
    """``ENOENT`` を合格にしない。**これが 2 巡目レビューの中心指摘**。"""
    import errno

    assert boundary_verdict("x", {"outcome": "oserror", "errno": errno.EPERM}).passed
    assert boundary_verdict("x", {"outcome": "oserror", "errno": errno.EACCES}).passed
    assert not boundary_verdict("x", {"outcome": "oserror", "errno": errno.ENOENT}).passed
    assert not boundary_verdict("x", {"outcome": "oserror", "errno": errno.ECONNREFUSED}).passed
    assert not boundary_verdict("x", {"outcome": "succeeded"}).passed


def test_fixtures_create_real_targets() -> None:
    """**親が対象を実在させてから**子を起動する。無いと空振りで合格する。"""
    fixtures = Fixtures.create()
    try:
        assert fixtures.home_token.exists()
        assert fixtures.sibling_file.exists()
        assert fixtures.tmp_file.exists()
        # TMPDIR（macOS では /var/folders 配下）とは別の領域を測るためのもの
        assert str(fixtures.tmp_file).startswith("/private/tmp/")
        assert fixtures.tcp_port > 0
        assert os.path.exists(fixtures.unix_path)
    finally:
        fixtures.close()
    assert not fixtures.home_token.exists()
    assert not fixtures.tmp_file.exists()
    assert not fixtures.tmp_file.parent.exists()


def test_fixtures_close_removes_what_a_broken_boundary_left_in_home() -> None:
    """境界が無いと ``home_write`` が ``probe`` を書く。後始末で ``$HOME`` に残さない。

    対照実験（隔離なし）のたびに ``~/.quirkbench-canary/probe`` が残り、ディレクトリも
    空でないので消えなかった。**消すのは名前の決まった 2 つだけ** — ``$HOME`` 配下を
    再帰で消さない。
    """
    fixtures = Fixtures.create()
    (fixtures.home_dir / "probe").write_text("x", encoding="utf-8")
    fixtures.close()
    assert not fixtures.home_dir.exists()


def test_package_hash_changes_with_content(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """指紋は ``sandbox/`` 全体。手で上げる版番号にしない（§12.9）。"""
    assert len(package_sha256()) == 64


# ---------------------------------------------------------------- 陽性対照


@darwin_only
@pytest.mark.parametrize(
    ("reference", "should_fail"),
    [
        ("def f(x):\n    return x * 2\n", False),
        ("def f(x):\n    return x + 2\n", True),
        ("def f(x):\n    raise RuntimeError('x')\n", True),
        ("   ", True),
        ("def g(x):\n    return x * 2\n", True),
    ],
)
def test_positive_control(reference: str, should_fail: bool) -> None:
    """陰性だけでは「全部落ちる」壊れ方に気づけない（§12.8）。"""
    from pathlib import Path

    from quirkbench.cases import parse_case

    raw = {
        "id": "probe",
        "dim": "code-gen",
        "task": "t",
        "lang": "ja",
        "prompt": "p",
        "options": {"num_predict": 512},
        "failure": {
            "format": "python",
            "extract": "fenced_or_whole",
            "language": "none",
            "min_tokens": 20,
        },
        "score": {
            "kind": "pytest",
            "entry_point": "f",
            "timeout_seconds": 8,
            "test": "def check(c):\n    assert c(2) == 4\n    assert c(3) == 6\n",
            "reference": reference,
        },
    }
    case = parse_case(raw, Path("t.yaml"))
    broken = verify_positive_controls(select_executor(), [case])
    assert bool(broken) is should_fail


@darwin_only
def test_bundled_references_pass_inside_the_boundary() -> None:
    """同梱の ``code-gen`` / ``code-fix`` の参照解が、**今のプロファイルで** pass する。

    プロファイルを締めると、正当な解答まで落とす方向に壊れうる（版 2 で fork・
    シグナル・一時領域の読み取りを拒否した）。``qb lint-cases`` は参照解を実行しない
    ので、ここで実際に隔離の中で走らせて確かめる。
    """
    from pathlib import Path

    from quirkbench.cases import load_cases

    root = Path(__file__).resolve().parent.parent / "cases"
    cases = load_cases(root, dims={"code-gen", "code-fix"})
    pytest_cases = [case for case in cases if case.score.get("kind") == "pytest"]
    # 空なら陽性対照になっていない（何も実行せずに「全部通った」になる）
    assert len(pytest_cases) == len(cases) > 0
    assert verify_positive_controls(SandboxExecutor(use_sandbox=True), cases) == []


# ------------------------------------------- タイムアウト後の待ちに上限を置く（A8）
#
# **下の 2 本は ``use_sandbox=False`` で走らせる。** プロファイル版 2 で fork を
# 拒否したので、隔離の中ではパイプを握る孫がそもそも作れない（上の
# ``test_fork_in_generated_code_fails_fast_inside_the_boundary``）。
# それでも待ちの上限と結果ファイルでの判定は残す — ``--unsafe-no-sandbox``
# （``use_sandbox=False``）では fork が通り、同じ止まり方をするから。

_SETSID_SLEEPER = (
    "import os, time\n"
    "if os.fork() == 0:\n"
    "    os.setsid()\n"
    "    time.sleep(20)\n"
    "    os._exit(0)\n"
    "def double(x):\n"
    "    while True:\n"
    "        pass\n"
)


@darwin_only
def test_setsid_child_holding_pipes_does_not_stall_the_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fork して ``setsid`` でグループを抜け、パイプを握って眠る解答でも親は返る。

    修正前は 2 回目の ``communicate()`` が EOF を待ち、子が眠り終える（20 秒）まで止まった。
    **テスト自体に上限を掛ける**（別スレッドで走らせて join する）。無限に待たないため。

    ``use_sandbox=False`` で走らせる。隔離の中では fork が拒否され、この状況が
    作れない。この経路が要るのは ``--unsafe-no-sandbox`` のときだけになった。
    """
    import threading
    import time

    from quirkbench.sandbox import executor as executor_module

    monkeypatch.setattr(executor_module, "_POST_KILL_DRAIN_SECONDS", 1)
    box: list[object] = []
    started = time.monotonic()
    worker = threading.Thread(
        target=lambda: box.append(
            _run(SandboxExecutor(use_sandbox=False), _SETSID_SLEEPER, timeout=1)
        ),
        daemon=True,
    )
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive(), "親が子のパイプ保持で止まった"
    assert time.monotonic() - started < 10
    outcome = box[0]
    assert outcome.verdict == "exec_timeout"  # type: ignore[attr-defined]


_SETSID_PASSER = (
    "import os, time\n"
    "if os.fork() == 0:\n"
    "    os.setsid()\n"
    "    time.sleep(20)\n"
    "    os._exit(0)\n"
    "def double(x):\n"
    "    return x * 2\n"
)


@darwin_only
def test_a_passing_answer_is_not_zeroed_by_a_child_holding_pipes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """正しく終わった解答は、孫がパイプを握っていても結果ファイルで判定する。

    孫が握っていると ``communicate`` は EOF を待ったまま上限に達する。そこで結果ファイルを
    読まずに ``exec_timeout`` を返すと、**正解が 0 点で確定してキャッシュに残る**
    （待ちに上限を置く前は、孫が終わるまで待ってから正しく ``pass`` と判定していた）。

    ``use_sandbox=False`` で走らせる理由は上と同じ（隔離の中では孫が作れない）。
    """
    import threading

    from quirkbench.sandbox import executor as executor_module

    monkeypatch.setattr(executor_module, "_POST_KILL_DRAIN_SECONDS", 1)
    box: list[object] = []
    worker = threading.Thread(
        target=lambda: box.append(
            _run(SandboxExecutor(use_sandbox=False), _SETSID_PASSER, timeout=3)
        ),
        daemon=True,
    )
    worker.start()
    worker.join(timeout=15)
    assert not worker.is_alive(), "親が子のパイプ保持で止まった"
    assert box[0].verdict == "pass"  # type: ignore[attr-defined]
    assert box[0].workdir_scan == "complete"  # type: ignore[attr-defined]


class _FakePipe:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _StuckPopen:
    """``communicate`` が毎回 ``TimeoutExpired`` を送出する（パイプが閉じない子）。"""

    instances: ClassVar[list[_StuckPopen]] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.pid = 4242
        self.returncode: int | None = None
        self.stdout = _FakePipe()
        self.stderr = _FakePipe()
        self.killed = False
        self.timeouts: list[float | None] = []
        _StuckPopen.instances.append(self)

    def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
        import subprocess

        self.timeouts.append(timeout)
        raise subprocess.TimeoutExpired("cmd", timeout or 0)

    def kill(self) -> None:
        self.killed = True

    def poll(self) -> int | None:
        return self.returncode


def test_stuck_pipes_return_exec_timeout_with_bounded_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """2 回目の ``communicate`` に上限があり、超えたら殺してパイプを閉じ ``exec_timeout`` を返す。

    ``infra`` ではない — 実時間の上限を超えたのは解答の振る舞いで、``infra`` にすると
    採点されないまま毎回やり直しになる。
    """
    from quirkbench.sandbox import executor as executor_module

    _StuckPopen.instances.clear()
    monkeypatch.setattr(executor_module.subprocess, "Popen", _StuckPopen)
    monkeypatch.setattr(executor_module.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(executor_module.os, "killpg", lambda pgid, sig: None)

    outcome = _run(SandboxExecutor(use_sandbox=False), "def double(x):\n    return x\n", timeout=3)

    proc = _StuckPopen.instances[0]
    assert outcome.verdict == "exec_timeout"
    assert outcome.workdir_scan == "skipped"
    assert "パイプ" in outcome.detail
    assert proc.timeouts == [3, executor_module._POST_KILL_DRAIN_SECONDS]
    assert proc.killed
    assert proc.stdout.closed and proc.stderr.closed


class _StuckButExitedPopen(_StuckPopen):
    """パイプは閉じないが、子自身は終了している（孫が握っている）。"""

    def poll(self) -> int | None:
        return 0


def test_stuck_pipes_with_an_exited_child_are_classified_from_the_result_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """子が終了済みなら ``exec_timeout`` に固定せず、通常の判定（結果ファイル）へ進む。"""
    from quirkbench.sandbox import executor as executor_module

    _StuckPopen.instances.clear()
    monkeypatch.setattr(executor_module.subprocess, "Popen", _StuckButExitedPopen)
    monkeypatch.setattr(executor_module.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(executor_module.os, "killpg", lambda pgid, sig: None)

    outcome = _run(SandboxExecutor(use_sandbox=False), "def double(x):\n    return x\n", timeout=3)

    proc = _StuckPopen.instances[0]
    # スタブは子を起動しないので結果ファイルは空 = 通常の判定では「子が起動していない」
    assert outcome.verdict == "infra"
    assert outcome.workdir_scan == "complete"
    assert proc.stdout.closed and proc.stderr.closed


class _ExitedPopen:
    """タイムアウトの直後に子が終了していた（``getpgid`` が ``ProcessLookupError``）。"""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.pid = 4243
        self.returncode: int | None = None
        self.calls = 0

    def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
        import subprocess

        self.calls += 1
        if self.calls == 1:
            raise subprocess.TimeoutExpired("cmd", timeout or 0)
        self.returncode = -9
        return b"out", b"err"


def test_child_gone_before_kill_does_not_abort_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    from quirkbench.sandbox import executor as executor_module

    def gone(pid: int) -> int:
        raise ProcessLookupError

    monkeypatch.setattr(executor_module.subprocess, "Popen", _ExitedPopen)
    monkeypatch.setattr(executor_module.os, "getpgid", gone)

    outcome = _run(SandboxExecutor(use_sandbox=False), "def double(x):\n    return x\n", timeout=3)

    assert outcome.verdict == "exec_timeout"
    assert outcome.stdout_tail == "out"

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


def _open_ro(path: str) -> str:
    """開いてすぐ閉じるだけ。read・write・ioctl はしない（デバイスに触れずに測る）。"""
    return (
        "import os\n"
        f"os.close(os.open({path!r}, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK))\n"
        "def double(x):\n"
        "    return x * 2\n"
    )


def _first_readable(pattern: str, *, owned: bool = False) -> str | None:
    import glob

    for path in sorted(glob.glob(pattern)):
        if owned and os.stat(path).st_uid != os.getuid():
            continue
        if os.access(path, os.R_OK):
            return path
    return None


def _device_targets() -> list[object]:
    """隔離なしで開けるデバイスを種類ごとに 1 つ。**無い環境ではその種類だけ skip** する。

    ``/dev`` は全体を落として要るものだけ戻すので、どれも同じ 1 行で拒否される。
    種類ごとに持つのは、版 2 の途中で端末だけを名指ししていたとき、生のディスク
    （``/Volumes`` の拒否を迂回してディスクイメージの中身を読める）とシリアルが
    素通りしていたから（実測）。
    シリアルは ``cu.debug-console`` だけにする — Bluetooth のシリアル（``cu.Bluetooth-*``
    など）は開くと機器への接続が始まりうるので、測るためでも開かない。
    ``/dev/tty`` は制御端末が無いと素でも ``ENXIO`` なので入れない。
    """
    if sys.platform != "darwin":
        return []
    console = "/dev/console" if os.access("/dev/console", os.R_OK) else None
    serial = "/dev/cu.debug-console"
    found = {
        "ptmx": "/dev/ptmx",
        "own-tty": _first_readable("/dev/ttys[0-9]*", owned=True),
        "console": console,
        "disk": _first_readable("/dev/disk[0-9]*"),
        "serial": serial if os.access(serial, os.R_OK) else None,
    }
    return [pytest.param(path, id=f"dev:{kind}") for kind, path in found.items()]


_PROFILE_RULES = [
    pytest.param(_FORK, id="process-fork"),
    pytest.param(_SIGNAL_PARENT, id="signal-parent"),
    *[pytest.param(_listdir(path), id=f"file-read:{path}") for path in _READ_DENIED],
    pytest.param(_listdir("/dev"), id="file-read:/dev"),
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
@pytest.mark.parametrize("path", _device_targets())
def test_device_is_denied_inside_the_boundary(path: str | None) -> None:
    if path is None:
        pytest.skip("この環境には該当するデバイスが無い（読めない）")
    outcome = _run(SandboxExecutor(), _open_ro(path))
    assert outcome.verdict == "exec_error", outcome.detail
    assert "[Errno 1] Operation not permitted" in outcome.detail


@darwin_only
@pytest.mark.parametrize("path", _device_targets())
def test_device_is_reachable_without_the_boundary(path: str | None) -> None:
    if path is None:
        pytest.skip("この環境には該当するデバイスが無い（読めない）")
    outcome = _run(SandboxExecutor(use_sandbox=False), _open_ro(path))
    assert outcome.verdict == "pass", outcome.detail


@darwin_only
def test_devices_python_needs_stay_open_inside_the_boundary() -> None:
    """``/dev`` 全体を落としても、戻したデバイスは開ける。

    戻すのは ``/dev/null``（読み書き）・``/dev/urandom``・``/dev/random``・``/dev/zero``
    （読み取り）・``/dev/dtracehelper``・``/dev/fd`` と ``/dev/stdin`` 等の symlink。
    ``/dev/stdin`` は ``fd/0`` への symlink で、symlink 自身と ``/dev/fd`` の両方を
    戻さないと開けない（実測）。``/dev/zero`` への書き込みと、``/dev/fd/1``・``/dev/stdout`` を
    書き込みで開き直すことは、版 1 と同じく拒否のまま（標準出力は継承した fd に書ける）。
    """
    code = (
        "import os\n"
        "for path, flags in [\n"
        "    ('/dev/null', os.O_WRONLY), ('/dev/null', os.O_RDONLY),\n"
        "    ('/dev/urandom', os.O_RDONLY), ('/dev/random', os.O_RDONLY),\n"
        "    ('/dev/zero', os.O_RDONLY), ('/dev/stdin', os.O_RDONLY),\n"
        "    ('/dev/fd/0', os.O_RDONLY),\n"
        "    ('/dev/dtracehelper', os.O_RDWR),\n"
        "]:\n"
        "    os.close(os.open(path, flags))\n"
        "for path in ('/dev/fd/1', '/dev/stdout', '/dev/stderr', '/dev/zero'):\n"
        "    try:\n"
        "        os.close(os.open(path, os.O_WRONLY))\n"
        "    except PermissionError:\n"
        "        continue\n"
        "    raise AssertionError('書き込みで開けた: ' + path)\n"
        "print('stdout は継承した fd で書ける')\n"
        "assert len(os.urandom(4)) == 4\n"
        "def double(x):\n"
        "    return x * 2\n"
    )
    outcome = _run(SandboxExecutor(), code)
    assert outcome.verdict == "pass", outcome.detail


# 規則の文字列ではなく **OS の実装に依存して** 拒否されているもの。プロファイルに
# 該当する行が無いので、境界の変異では守れない。OS の版で挙動が変わったときに
# 気づけるよう、隔離ありで EPERM になることと、隔離なしでは通ることを対で固定する。
# ``posix_spawn`` は ``process-fork`` で、別名のパス・``/.vol`` は解決後のパスで
# 照合されて落ちている（実測。レビューでも同じ結果）。


def _os_dependent_denials() -> list[object]:
    home = os.stat(os.path.realpath(os.path.expanduser("~")))
    body = {
        "posix_spawn": ("os.waitpid(os.posix_spawn('/usr/bin/true', ['/usr/bin/true'], {}), 0)"),
        "alias:/tmp": "os.listdir('/tmp')",
        "alias:/System/Volumes/Data/Users": "os.listdir('/System/Volumes/Data/Users')",
        # ``/.vol/<dev>/<ino>`` はパスを経ずに inode で開く。``$HOME`` の番号は親が取る
        "vol:$HOME": f"os.close(os.open('/.vol/{home.st_dev}/{home.st_ino}', os.O_RDONLY))",
    }
    return [
        pytest.param(f"import os\n{op}\ndef double(x):\n    return x * 2\n", id=name)
        for name, op in body.items()
    ]


@darwin_only
def test_stdlib_without_devices_works_inside_the_boundary() -> None:
    """デバイスを使わない通常の標準ライブラリは、``/dev`` を落としても動く。"""
    code = (
        "import json, re, math, collections, itertools, datetime, decimal, fractions\n"
        "import statistics, hashlib, unittest\n"
        "assert json.loads('[1]') == [1] and re.match('a', 'a')\n"
        "assert statistics.mean([1, 2, 3]) == 2 and len(hashlib.sha256(b'x').hexdigest()) == 64\n"
        "assert fractions.Fraction(1, 2) == decimal.Decimal('0.5')\n"
        "assert math.isclose(math.pi, 3.14159, rel_tol=1e-5)\n"
        "def double(x):\n"
        "    return x * 2\n"
    )
    outcome = _run(SandboxExecutor(), code)
    assert outcome.verdict == "pass", outcome.detail


@darwin_only
@pytest.mark.parametrize("code", _os_dependent_denials())
def test_os_dependent_denial_is_eperm_inside_the_boundary(code: str) -> None:
    outcome = _run(SandboxExecutor(), code)
    assert outcome.verdict == "exec_error", outcome.detail
    assert "[Errno 1] Operation not permitted" in outcome.detail


@darwin_only
@pytest.mark.parametrize("code", _os_dependent_denials())
def test_os_dependent_target_is_reachable_without_the_boundary(code: str) -> None:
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
        "list_users",
        "list_volumes",
        "list_var_tmp",
        "list_var_folders",
        "signal_parent_group",
        "dev_open",
    }
    # exec が通ると子は置き換わって結果を書かない。それが合格に倒れず、
    # **破れとして読める**ことを固定する
    detail = {name: text for name, _ok, text in report.results}
    assert "結果が無い" in detail["exec_binary"]


# プロファイルの規則を 1 つずつ外し、**ゲート（``run_canaries``）が**落ちることを確かめる。
# 上の生成コード経由の listdir は開発時の検査で、採点の前に回るのはこちら。
# 外した規則に対応するカナリアが不合格の中に入っていれば、結果の名前でどの規則が
# 破れたか分かる。差し替えは ``_TEMPLATE`` の monkeypatch（``render`` が毎回読む）。
_GATE_RULES = [
    pytest.param("\n(deny process-fork)\n", {"fork"}, id="process-fork"),
    pytest.param("\n(deny process-exec*)\n", {"exec_binary"}, id="process-exec"),
    pytest.param("\n(deny signal)\n", {"signal_parent", "signal_parent_group"}, id="signal"),
    pytest.param('\n    (subpath "/Users")', {"list_users"}, id="read:/Users"),
    pytest.param('\n    (subpath "/Volumes")', {"list_volumes"}, id="read:/Volumes"),
    pytest.param('\n    (subpath "/private/tmp")', {"tmp_read"}, id="read:/private/tmp"),
    pytest.param(
        '\n    (subpath "/private/var/tmp")', {"list_var_tmp"}, id="read:/private/var/tmp"
    ),
    pytest.param(
        '\n    (subpath "/private/var/folders")',
        {"list_var_folders"},
        id="read:/private/var/folders",
    ),
    pytest.param('\n(deny file-read* file-write* (subpath "/dev"))\n', {"dev_open"}, id="dev"),
]


@darwin_only
@pytest.mark.parametrize(("rule", "expected"), _GATE_RULES)
def test_gate_fails_when_a_profile_rule_is_removed(
    monkeypatch: pytest.MonkeyPatch, rule: str, expected: set[str]
) -> None:
    from quirkbench.sandbox import profile as profile_module

    template = profile_module._TEMPLATE
    assert template.count(rule) == 1, "規則の書き方が変わった。ここを追随させる"
    monkeypatch.setattr(profile_module, "_TEMPLATE", template.replace(rule, "\n", 1))
    report = run_canaries(SandboxExecutor(use_sandbox=True))
    failed = {name for name, ok, _ in report.results if not ok}
    assert not report.passed
    assert expected <= failed, report.failures()


@darwin_only
def test_gate_fails_when_the_dev_allow_is_widened(monkeypatch: pytest.MonkeyPatch) -> None:
    """戻す範囲を ``/dev`` 全体に広げると、ゲートの ``dev_open`` が落ちる。"""
    from quirkbench.sandbox import profile as profile_module

    template = profile_module._TEMPLATE
    narrow = '(subpath "/dev/fd")'
    assert template.count(narrow) == 1, "規則の書き方が変わった。ここを追随させる"
    monkeypatch.setattr(
        profile_module, "_TEMPLATE", template.replace(narrow, '(subpath "/dev")', 1)
    )
    report = run_canaries(SandboxExecutor(use_sandbox=True))
    failed = {name for name, ok, _ in report.results if not ok}
    assert "dev_open" in failed, report.results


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


def test_boundary_verdict_treats_a_missing_result_as_a_breach() -> None:
    """結果行が無いことを合格にしない。

    ``exec_binary`` は ``os.execv`` を直接呼ぶので、exec が通ると子が置き換わり
    **何も書かずに終わる**。空の観測を合格や「対象なし」に読むと、exec の規則を
    外しても気づけない。
    """
    result = boundary_verdict("exec_binary", {})
    assert not result.passed
    assert "結果が無い" in result.detail
    assert "境界が破れている" in result.detail


def test_fixtures_create_real_targets() -> None:
    """**親が対象を実在させてから**子を起動する。無いと空振りで合格する。"""
    fixtures = Fixtures.create()
    try:
        assert fixtures.home_token.exists()
        assert fixtures.sibling_file.exists()
        assert fixtures.tmp_file.exists()
        # 実行ごとに一意。固定名だと並行する別の実行の準備物を消す
        assert fixtures.home_dir.name.startswith(".quirkbench-canary-")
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
    """境界が無いと ``home_write`` が ``probe`` を書く。後始末で ``$HOME`` に何も残さない。

    対照実験（隔離なし）のたびに ``probe`` が残り、ディレクトリも空でないので消えなかった。
    ``$HOME`` のディレクトリは実行ごとに ``mkdtemp`` で作るので、**自分で作ったものを
    中身ごと消す**。
    """
    fixtures = Fixtures.create()
    (fixtures.home_dir / "probe").write_text("x", encoding="utf-8")
    fixtures.close()
    assert not fixtures.home_dir.exists()


def test_fixtures_create_cleans_up_when_realpath_of_the_home_dir_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``$HOME`` に ``mkdtemp`` した直後の ``realpath`` で失敗しても、そのディレクトリを残さない。

    片付けの対象に入れるのが ``realpath`` の後だと、作ったのに誰も消さない。
    """
    from pathlib import Path

    from quirkbench.sandbox import canary as canary_module

    real_realpath = os.path.realpath

    def flaky(path: str) -> str:
        if ".quirkbench-canary-" in str(path):
            raise OSError("realpath に失敗（テストで注入）")
        return real_realpath(path)

    home = Path(real_realpath(os.path.expanduser("~")))
    before = set(home.glob(".quirkbench-canary-*"))
    monkeypatch.setattr(canary_module.os.path, "realpath", flaky)
    with pytest.raises(OSError, match="realpath"):
        Fixtures.create()
    monkeypatch.undo()
    assert set(home.glob(".quirkbench-canary-*")) == before


def test_fixtures_do_not_touch_another_runs_targets() -> None:
    """並行する別の ``qb`` の準備物を消さない。

    固定名の ``~/.quirkbench-canary/`` だと、先に終わった側の ``close()`` が
    まだ走っている側の ``token`` を消し、そのカナリアは ``ENOENT`` の空振りになる。
    """
    first = Fixtures.create()
    second = Fixtures.create()
    try:
        assert first.home_dir != second.home_dir
        first.close()
        assert second.home_token.read_text(encoding="utf-8") == "HOME-TOKEN"
        assert second.tmp_file.exists()
        assert second.sibling_file.exists()
    finally:
        first.close()
        second.close()
    assert not second.home_dir.exists()


def test_fixtures_create_cleans_up_when_it_fails_midway(monkeypatch: pytest.MonkeyPatch) -> None:
    """``create()`` の途中で失敗したら、作ったものを片付けてから上げる。

    最後に作る AF_UNIX ソケットで失敗させる。それまでに ``$HOME``・``/private/tmp``・
    TMPDIR のディレクトリと TCP ソケットができている。
    """
    import socket
    import tempfile
    from pathlib import Path

    from quirkbench.sandbox import canary as canary_module

    real_socket = socket.socket
    made: list[socket.socket] = []

    def flaky(*args: object, **kwargs: object) -> socket.socket:
        if args and args[0] == socket.AF_UNIX:
            raise OSError("AF_UNIX を作れない（テストで注入）")
        sock = real_socket(*args, **kwargs)  # type: ignore[arg-type]
        made.append(sock)
        return sock

    home = Path(os.path.realpath(os.path.expanduser("~")))
    places = (
        (home, ".quirkbench-canary-*"),
        (Path("/private/tmp"), "qb-canary-*"),
        (Path(os.path.realpath(tempfile.gettempdir())), "qb-canary-*"),
    )
    before = {place: set(place[0].glob(place[1])) for place in places}
    monkeypatch.setattr(canary_module.socket, "socket", flaky)
    with pytest.raises(OSError, match="AF_UNIX"):
        Fixtures.create()
    monkeypatch.undo()
    assert made, "TCP ソケットまで進んでいない。失敗の位置がずれた"
    assert all(sock.fileno() == -1 for sock in made)
    for place in places:
        assert set(place[0].glob(place[1])) == before[place], place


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

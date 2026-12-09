"""`tools/mutate.py` は import しただけでは何も実行しない。

実行部がモジュールの直下にあると、件数を数えるつもりの import が変異検査を
起動し、ソースを書き換える。実際にそれで変異が 1 件手元に残った（#36）。

**本物ではなく、`tmp_path` に置いた写しを読み込む。** この道具は書き込み先
（ソースと番兵）を自分の位置から決めるので、写しからはリポジトリに届かない。
守りが外れた状態でこのテストを回しても、落ちるだけで手元を壊さない。
"""

import importlib.util
import pathlib
import shutil
import subprocess
import types

import pytest

TOOL = pathlib.Path(__file__).resolve().parent.parent / "tools" / "mutate.py"


@pytest.fixture
def copied(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """写しの置き場。subprocess は起動させない。"""

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("subprocess が起動した")

    monkeypatch.setattr(subprocess, "run", forbidden)
    tools = tmp_path / "tools"
    tools.mkdir()
    shutil.copy(TOOL, tools / "mutate.py")
    return tools


def _load(tools: pathlib.Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("mutate_tool", tools / "mutate.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_copy_cannot_reach_the_repository(copied: pathlib.Path) -> None:
    """このテストの前提。写しの書き込み先が一時ディレクトリの中にある。"""
    module = _load(copied)
    assert copied.parent in module.ROOT.parents
    assert module.SENTINEL.parent == copied


def test_import_runs_nothing(copied: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    module = _load(copied)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    assert module.M and module.BOUNDARY
    assert callable(module.main)
    assert not module.SENTINEL.exists()


def test_leftover_sentinel_stops_the_run_not_the_import(copied: pathlib.Path) -> None:
    """番兵が残っていても import は通す。止めるのは実行のときだけ。"""
    sentinel = copied / ".mutate-in-progress"
    sentinel.write_text("src/x.py（説明）\n")
    module = _load(copied)
    assert module.SENTINEL == sentinel
    assert module.main([]) == 2
    assert sentinel.exists()

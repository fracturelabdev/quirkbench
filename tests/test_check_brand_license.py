"""`tools/check-brand-license.py` の検査が、除外の削除を実際に捕まえること。

ファイル名にハイフンがあり import できないので、パスから読み込む。
検査対象のルートは `monkeypatch` で一時ディレクトリに差し替える。
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"


def _load() -> ModuleType:
    # 読み込む間だけ `tools/` を足し、読み込んだら元に戻す
    sys.path.insert(0, str(TOOLS))
    try:
        spec = importlib.util.spec_from_file_location(
            "check_brand_license", TOOLS / "check-brand-license.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(TOOLS))
    return mod


cbl = _load()

_FILES = [
    "LICENSE",
    "README.md",
    "CONTRIBUTING.md",
    "assets/LICENSE",
    "assets/logo.svg",
    "assets/logo-mono.svg",
    "assets/favicon.svg",
    "site/favicon.svg",
    "site/og.png",
    "tools/og.svg",
]


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """実物の一式を一時ディレクトリへ複製し、検査の対象をそこへ向ける。"""
    for name in _FILES:
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / name, dest)
    monkeypatch.setattr(cbl, "QB", tmp_path)
    monkeypatch.setattr(cbl, "ASSETS", tmp_path / "assets")
    # 原本は非公開で CI に無い。存在しない場所へ向けて照合を飛ばす
    monkeypatch.setattr(cbl, "MASTER", tmp_path / "no-master")
    return tmp_path


def _problems(capsys: pytest.CaptureFixture[str]) -> str:
    return capsys.readouterr().err


def test_clean_set_has_no_findings(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cbl.main() == 0
    assert _problems(capsys) == ""


def test_license_without_exception_section_is_flagged(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = (root / "LICENSE").read_text(encoding="utf-8")
    # MIT の本文（"BUT NOT LIMITED"）だけを残し、例外の節を丸ごと消す
    (root / "LICENSE").write_text(text.split("\n---\n")[0] + "\n", encoding="utf-8")
    assert cbl.main() == 1
    assert "LICENSE に 'EXCEPTION'" in _problems(capsys)


@pytest.mark.parametrize("name", ["LICENSE", "README.md", "CONTRIBUTING.md"])
@pytest.mark.parametrize("copy", ["site/favicon.svg", "site/og.png", "tools/og.svg"])
def test_missing_symbol_copy_name_is_flagged(
    root: Path, capsys: pytest.CaptureFixture[str], name: str, copy: str
) -> None:
    path = root / name
    path.write_text(path.read_text(encoding="utf-8").replace(copy, "x"), encoding="utf-8")
    assert cbl.main() == 1
    assert f"{name} に {copy!r}" in _problems(capsys)


@pytest.mark.parametrize("copy", ["site/favicon.svg", "site/og.png", "tools/og.svg"])
def test_missing_symbol_copy_file_is_flagged(
    root: Path, capsys: pytest.CaptureFixture[str], copy: str
) -> None:
    (root / copy).unlink()
    assert cbl.main() == 1
    assert f"{copy} が無い" in _problems(capsys)


def test_favicon_copy_that_differs_from_assets_is_flagged(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "site/favicon.svg").write_bytes(b"<svg/>")
    assert cbl.main() == 1
    assert "site/favicon.svg が assets/favicon.svg と一致しない" in _problems(capsys)


def test_japanese_note_names_the_symbol_copies() -> None:
    # 日本語の説明が `assets/` だけを対象外と読める書き方に戻らないこと
    text = (REPO / "LICENSE").read_text(encoding="utf-8")
    ja = text.split("\n---\n")[-1]
    assert "シンボルの複製" in ja

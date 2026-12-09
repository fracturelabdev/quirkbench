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
    assert f"{name} の例外の節に {copy!r}" in _problems(capsys)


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


def _rewrite(root: Path, name: str, old: str, new: str) -> None:
    path = root / name
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (name, old)
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_word_moved_out_of_exception_section_is_flagged(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # README の例外の節から語を外し、無関係な節へ移す。文書のどこかにはあるので、
    # 全文で探す形では通っていた
    _rewrite(root, "README.md", "**All rights reserved** です", "です")
    _rewrite(root, "README.md", "## 貢献\n", "## 貢献\n\nAll rights reserved\n")
    assert cbl.main() == 1
    assert "README.md の例外の節に 'All rights reserved'" in _problems(capsys)


@pytest.mark.parametrize("name", ["README.md", "CONTRIBUTING.md"])
def test_copy_name_moved_out_of_exception_section_is_flagged(
    root: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    # 複製の名前を例外の節から外し、文書の末尾の別の節へ移す
    _rewrite(root, name, "`site/og.png`", "`x`")
    path = root / name
    path.write_text(path.read_text(encoding="utf-8") + "\n# 付録\n\n`site/og.png`\n")
    assert cbl.main() == 1
    assert f"{name} の例外の節に 'site/og.png'" in _problems(capsys)


def test_word_moved_above_the_exception_in_license_is_flagged(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 例外の文から語を消し、MIT の本文（EXCEPTION より前）に置く
    path = root / "LICENSE"
    text = path.read_text(encoding="utf-8")
    head, mark, tail = text.partition("EXCEPTION")
    wrapped = "NOT\ncovered by the MIT License"  # 実物では折り返しをまたぐ
    assert mark and tail.count(wrapped) == 1
    tail = tail.replace(wrapped, "not covered")
    path.write_text("NOT covered by the MIT License\n\n" + head + mark + tail, encoding="utf-8")
    assert cbl.main() == 1
    assert "LICENSE の例外の節に 'NOT covered by the MIT License'" in _problems(capsys)


@pytest.mark.parametrize(
    ("name", "word"), [("README.md", "ライセンス"), ("CONTRIBUTING.md", "ブランド資産")]
)
def test_missing_exception_section_is_flagged(
    root: Path, capsys: pytest.CaptureFixture[str], name: str, word: str
) -> None:
    path = root / name
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line.replace(word, "x") if line.startswith("#") else line for line in lines]
    path.write_text("".join(kept), encoding="utf-8")
    assert cbl.main() == 1
    assert f"{name} に {word!r} を含む例外の節が無い" in _problems(capsys)


def test_sections_are_not_pooled(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 例外の節から複製の名前を外し、見出しに同じ語を含む別の節へ移す。
    # 節を合算すると、語は元の節、名前は別の節で揃って見えてしまう
    _rewrite(root, "README.md", "`site/og.png`", "`x`")
    path = root / "README.md"
    path.write_text(
        path.read_text(encoding="utf-8") + "\n## ライセンス検査の回し方\n\n`site/og.png`\n",
        encoding="utf-8",
    )
    assert cbl.main() == 1
    assert "README.md の例外の節に 'site/og.png'" in _problems(capsys)


def test_hash_inside_a_code_block_does_not_end_the_section(root: Path) -> None:
    # 例外の節の先頭にコードブロックを置く。中の `# ` を見出しと読むと、節がそこで切れる
    _rewrite(
        root,
        "README.md",
        "## ライセンス\n",
        "## ライセンス\n\n```sh\n# 検査を回す\nuv run python tools/check-brand-license.py\n```\n",
    )
    assert cbl.main() == 0


def test_heading_inside_a_code_block_does_not_start_a_section(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 本物の節の見出しを言い換えて消し、同じ見出しをコードブロックの中にだけ置く
    _rewrite(root, "CONTRIBUTING.md", "### ブランド資産には触れないでください", "### 触れないもの")
    path = root / "CONTRIBUTING.md"
    path.write_text(
        path.read_text(encoding="utf-8") + "\n```md\n### ブランド資産\n```\n", encoding="utf-8"
    )
    assert cbl.main() == 1
    assert "CONTRIBUTING.md に 'ブランド資産' を含む例外の節が無い" in _problems(capsys)


_NEEDLES = "assets/ All rights reserved site/favicon.svg site/og.png tools/og.svg"


def _replace_license_section(root: Path, body: str) -> None:
    """README の例外の節（末尾の節）を丸ごと差し替える。"""
    path = root / "README.md"
    head, mark, _ = path.read_text(encoding="utf-8").partition("## ライセンス\n")
    assert mark
    path.write_text(head + body, encoding="utf-8")


def test_section_inside_a_longer_fence_is_not_a_section(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 4 つで開いたコードブロックは、3 つの行では閉じない。中の見出しは本文ではない
    _replace_license_section(root, f"````md\n```\n## ライセンス\n{_NEEDLES}\n````\n")
    assert cbl.main() == 1
    assert "README.md に 'ライセンス' を含む例外の節が無い" in _problems(capsys)


def test_words_inside_a_code_block_do_not_count(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 語が例のコードブロックの中にしか無い
    _replace_license_section(root, f"## ライセンス\n\n本文\n\n```text\n{_NEEDLES}\n```\n")
    assert cbl.main() == 1
    assert "README.md の例外の節に 'All rights reserved'" in _problems(capsys)


@pytest.mark.parametrize("opener", ["~~~", "```", "~~~~"])
def test_unclosed_code_block_is_flagged(
    root: Path, capsys: pytest.CaptureFixture[str], opener: str
) -> None:
    # 閉じ忘れ（記号の違う行・短い行では閉じない）。後ろの内容で不足を埋めさせない
    closer = "```" if opener.startswith("~") else "~~~"
    _replace_license_section(root, f"## ライセンス\n\n{opener}\n{closer}\n## 付録\n{_NEEDLES}\n")
    assert cbl.main() == 1
    assert "README.md に閉じていないコードブロックがある" in _problems(capsys)


def test_tab_indented_fence_does_not_close_a_code_block(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # タブで字下げした ``` は閉じ行ではない。後ろの語はコードブロックの中のまま
    _replace_license_section(root, f"## ライセンス\n\n```\n\t```\n{_NEEDLES}\n")
    assert cbl.main() == 1
    assert "README.md に閉じていないコードブロックがある" in _problems(capsys)


@pytest.mark.parametrize("indent", ["    ", "\t"])
def test_words_in_an_indented_code_block_do_not_count(
    root: Path, capsys: pytest.CaptureFixture[str], indent: str
) -> None:
    _replace_license_section(root, f"## ライセンス\n\n本文\n\n{indent}{_NEEDLES}\n")
    assert cbl.main() == 1
    assert "README.md の例外の節に 'All rights reserved'" in _problems(capsys)


def test_rewording_that_keeps_the_meaning_still_passes(root: Path) -> None:
    """見出しの言い回しと空行を変えただけでは落とさない。"""
    _rewrite(root, "README.md", "## ライセンス\n", "## ライセンスとブランド資産\n")
    _rewrite(root, "LICENSE", "They are All rights reserved.", "\n\nThey are All rights reserved.")
    path = root / "CONTRIBUTING.md"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("`site/favicon.svg`", "\n\n`site/favicon.svg`", 1))
    assert cbl.main() == 0


@pytest.mark.parametrize("copy", ["site/og.png", "tools/og.svg"])
def test_symbol_copy_with_changed_content_is_flagged(
    root: Path, capsys: pytest.CaptureFixture[str], copy: str
) -> None:
    # 実在はするが中身が違う。一時ディレクトリの複製だけを書き換える
    path = root / copy
    path.write_bytes(path.read_bytes() + b"\n")
    assert cbl.main() == 1
    err = _problems(capsys)
    assert f"{copy} の中身が想定の SHA-256 と違う" in err
    assert "SYMBOL_COPY_SHA256" in err


def test_real_symbol_copies_match_recorded_hashes() -> None:
    import hashlib

    for copy, digest in cbl.SYMBOL_COPY_SHA256.items():
        assert hashlib.sha256((REPO / copy).read_bytes()).hexdigest() == digest

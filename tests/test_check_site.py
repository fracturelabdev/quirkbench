"""`tools/check-site.py` の og:image 検査と、`main()` の経路。

ファイル名にハイフンがあり import できないので、パスから読み込む。
"""

from __future__ import annotations

import importlib.util
import struct
import sys
import zlib
from pathlib import Path
from types import ModuleType

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"
HOST = "https://quirkbench.fracturelab.dev/"


def _load() -> ModuleType:
    # `_shared` を引く間だけ `tools/` を足し、読み込んだら元に戻す
    sys.path.insert(0, str(TOOLS))
    try:
        spec = importlib.util.spec_from_file_location("check_site", TOOLS / "check-site.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(TOOLS))
    return mod


cs = _load()


def _png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


_GOOD_META: dict[str, str | None] = {
    "og:image": HOST + "og.png",
    "og:image:width": "1200",
    "og:image:height": "630",
    "og:image:alt": "代替テキスト",
    "twitter:card": "summary_large_image",
}


def _page(tmp: Path, **over: str | None) -> Path:
    """正しいメタ一式を書く。`over` で上書き（None で削除）。キーは `:` を `__` で書く。"""
    meta = dict(_GOOD_META)
    for key, value in over.items():
        meta[key.replace("__", ":")] = value
    lines = []
    for key, value in meta.items():
        if value is None:
            continue
        attr = "name" if key.startswith("twitter:") else "property"
        lines.append(f'<meta {attr}="{key}" content="{value}">')
    page = tmp / "index.html"
    page.write_text(f"<!doctype html><head>{''.join(lines)}</head><body></body>", encoding="utf-8")
    return page


def _raw_page(tmp: Path, head: str) -> Path:
    page = tmp / "index.html"
    page.write_text(f"<!doctype html><head>{head}</head><body></body>", encoding="utf-8")
    return page


def _run(site: Path, page: Path) -> list[str]:
    problems: list[str] = []
    cs._check_og_image(page, site, problems)
    return problems


@pytest.fixture
def site(tmp_path: Path) -> Path:
    d = tmp_path / "site"
    d.mkdir()
    (d / "og.png").write_bytes(_png(1200, 630))
    return d


# --- 基本の成否 -----------------------------------------------------


def test_ok(site: Path) -> None:
    assert _run(site, _page(site)) == []


def test_meta_missing(site: Path) -> None:
    problems = _run(site, _page(site, og__image=None))
    assert len(problems) == 1 and "og:image のメタ" in problems[0]


def test_file_missing(site: Path) -> None:
    (site / "og.png").unlink()
    problems = _run(site, _page(site))
    assert len(problems) == 1 and "無い" in problems[0]


def test_wrong_size(site: Path) -> None:
    (site / "og.png").write_bytes(_png(1200, 600))
    problems = _run(site, _page(site, og__image__height="600"))
    assert len(problems) == 1 and "1200x600" in problems[0]


def test_not_png(site: Path) -> None:
    (site / "og.png").write_bytes(b"GIF89a" + b"\0" * 40)
    problems = _run(site, _page(site))
    assert len(problems) == 1 and "PNG" in problems[0]


def test_non_absolute_or_foreign_url(site: Path) -> None:
    """相対 URL や別ホストの画像は、貼られた先でカードに出ない・出どころが変わる。"""
    for url in (
        "/og.png",
        "og.png",
        "https://example.invalid/og.png",
        "http://" + HOST[8:] + "og.png",
    ):
        problems = _run(site, _page(site, og__image=url))
        assert len(problems) == 1 and "絶対 URL" in problems[0], url


# --- 1) site/ の外を見に行かない -------------------------------------


def test_parent_traversal_is_rejected(site: Path) -> None:
    (site.parent / "outside.png").write_bytes(_png(1200, 630))
    problems = _run(site, _page(site, og__image=HOST + "../outside.png"))
    assert len(problems) == 1 and "外" in problems[0]


def test_encoded_traversal_is_rejected(site: Path) -> None:
    (site.parent / "outside.png").write_bytes(_png(1200, 630))
    problems = _run(site, _page(site, og__image=HOST + "%2e%2e/outside.png"))
    assert len(problems) == 1 and "外" in problems[0]


def test_absolute_path_does_not_escape(site: Path) -> None:
    outside = site.parent / "abs.png"
    outside.write_bytes(_png(1200, 630))
    problems = _run(site, _page(site, og__image=HOST + str(outside)))  # `…dev//tmp/…`
    assert problems != []


def test_query_and_fragment_are_not_part_of_path(site: Path) -> None:
    for suffix in ("?v=1", "#x", "?v=1#x"):
        assert _run(site, _page(site, og__image=HOST + "og.png" + suffix)) == [], suffix


# --- 2) HTML として読む ---------------------------------------------


def test_commented_out_meta_does_not_count(site: Path) -> None:
    head = f'<!-- <meta property="og:image" content="{HOST}og.png"> -->'
    problems = _run(site, _raw_page(site, head))
    assert any("og:image のメタ" in p for p in problems)


def test_attribute_style_variations(site: Path) -> None:
    head = (
        f"<meta content='{HOST}og.png'\n   property = 'og:image' >"
        '<META PROPERTY="og:image:width" CONTENT="1200">'
        '<meta property="og:image:height"\ncontent="630">'
        '<meta property="og:image:alt" content="x">'
        '<meta name="twitter:card" content="summary_large_image">'
    )
    assert _run(site, _raw_page(site, head)) == []


def test_multiple_og_image_is_reported(site: Path) -> None:
    head = (
        f'<meta property="og:image" content="{HOST}og.png">'
        f'<meta property="og:image" content="{HOST}other.png">'
    )
    problems = _run(site, _raw_page(site, head))
    assert any("複数" in p for p in problems)


# --- 5) 付随メタ -----------------------------------------------------


@pytest.mark.parametrize("key", ["og__image__width", "og__image__height", "twitter__card"])
def test_companion_meta_missing(site: Path, key: str) -> None:
    problems = _run(site, _page(site, **{key: None}))
    assert len(problems) == 1


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("og__image__width", "1000"),
        ("og__image__height", "600"),
        ("og__image__width", "abc"),
        ("twitter__card", "summary"),
    ],
)
def test_companion_meta_mismatch(site: Path, key: str, value: str) -> None:
    problems = _run(site, _page(site, **{key: value}))
    assert len(problems) == 1


@pytest.mark.parametrize("alt", [None, "", "   "])
def test_alt_must_not_be_empty(site: Path, alt: str | None) -> None:
    problems = _run(site, _page(site, og__image__alt=alt))
    assert len(problems) == 1 and "alt" in problems[0]


# --- 4) PNG ヘッダ ---------------------------------------------------


def test_png_size_reads_ihdr() -> None:
    assert cs._png_size(_png(1200, 630)) == (1200, 630)
    assert cs._png_size(b"nope") is None


def test_png_size_rejects_truncated_ihdr() -> None:
    assert cs._png_size(_png(1200, 630)[:24]) is None  # 寸法までで切れている
    assert cs._png_size(_png(1200, 630)[:32]) is None  # CRC の 1 バイト手前
    assert cs._png_size(_png(1200, 630)[:33]) == (1200, 630)


def test_png_size_rejects_wrong_ihdr_length() -> None:
    data = bytearray(_png(1200, 630))
    data[8:12] = struct.pack(">I", 12)
    assert cs._png_size(bytes(data)) is None


# --- 3) main() の経路 ------------------------------------------------


@pytest.fixture
def mini_site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "mini"
    d.mkdir()
    _page(d)
    (d / "404.html").write_text("<!doctype html><title>404</title>", encoding="utf-8")
    (d / "og.png").write_bytes(_png(1200, 630))
    monkeypatch.setattr(cs, "SITE", d)
    return d


def test_main_ok(mini_site: Path) -> None:
    assert cs.main() == 0


def test_main_fails_without_image(mini_site: Path) -> None:
    (mini_site / "og.png").unlink()
    assert cs.main() == 1


def test_main_fails_without_index(mini_site: Path) -> None:
    (mini_site / "index.html").unlink()
    assert cs.main() == 1


def test_main_fails_without_og_meta(mini_site: Path) -> None:
    _page(mini_site, og__image=None)
    assert cs.main() == 1

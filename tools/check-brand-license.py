#!/usr/bin/env python
"""`assets/` とシンボルの複製が MIT の対象外であることが、実際に書かれているかを見る。

**このリポジトリは MIT で、`assets/` と、その外にあるシンボルの複製
（`site/favicon.svg`・`site/og.png`・`tools/og.svg`）だけが All rights reserved である。**
除外は 1 箇所に書けば効くものではない — 読み手が最初に見る場所が人によって違う。

    - `LICENSE`        : ライセンスを機械で判定する側が見る
    - `README.md`      : 人が最初に見る
    - `CONTRIBUTING.md`: PR を出す人が見る
    - `assets/LICENSE` : ディレクトリを丸ごと取った人が見る

**どれか 1 つでも欠けると、そこだけ見た人にとっては MIT のままになる。**
公開済みリポジトリなので、置いた版は取り消せない。

**コピーが原本とずれていないかも見る。** 原本は非公開の
`organization-design/brand/` にあり、`assets/` はそのコピーである。
ずれたまま公開すると、**どちらが正か分からないものが 2 つ**になる。
原本が無い環境（CI）では、その照合だけを飛ばす。

**語と複製の名前は、例外を述べている節の中で探す。** 文書のどこかにあれば通る形だと、
無関係な節へ移っても気づけない。範囲の決め方は文書の形に合わせる（`EXCEPTION_SCOPE`）。

    - `LICENSE`        : `EXCEPTION` を含む行から末尾まで（MIT の本文より後ろ）。
                         Markdown ではなく地の文なので、コードブロックは見ない
    - `README.md`      : 見出しに `ライセンス` を含む節
    - `CONTRIBUTING.md`: 見出しに `ブランド資産` を含む節
    - `assets/LICENSE` : ファイル全体（このファイル自体が例外の文書なので）

節は見出し行から、同じ深さ以上の次の見出しの手前まで。**見出しは語を含むかで探し、
段落の切り方は見ない** — 見出しの言い回しや空行を変えただけで落ちる検査は、外される。
コードブロックの中は範囲に入れず、閉じていなければそれ自体を指摘する。
語を含む節が複数あれば、**1 つの節に全部が揃っていること**を求める（節をまたいで合算しない）。
目印（見出しの語・`EXCEPTION`）が見つからなければ、それ自体を指摘する。

**`site/og.png` と `tools/og.svg` は実在だけでなく中身も見る。** 実在だけだと、
別の画像への差し替えが All rights reserved の外で起きても通る。SHA-256 を
`SYMBOL_COPY_SHA256` に定数で持ち、一致しなければ落ちる。
**正当に差し替えるときは、新しいファイルの SHA-256（`shasum -a 256 <file>`）で
この定数も同じ変更の中で書き換える。** `site/favicon.svg` は `assets/favicon.svg` との
一致で見ているので、ここには持たない。

    uv run python tools/check-brand-license.py
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import sys

QB = pathlib.Path(__file__).resolve().parent.parent
ASSETS = QB / "assets"
#: 原本。**非公開リポジトリなので CI には存在しない**
MASTER = QB.parent / "organization-design" / "brand"

#: `assets/` のファイルと、原本での名前
COPIES = {
    "logo.svg": "quirkbench-mark.svg",
    "logo-mono.svg": "quirkbench-mark-mono.svg",
    "favicon.svg": "quirkbench-favicon.svg",
}

#: 除外が書かれていなければならない場所と、そこに要る語
REQUIRED = {
    # **"NOT" だけでは足りない。** MIT の本文（"BUT NOT LIMITED"）にもあり、
    # 例外の節を丸ごと消しても通ってしまう。節の見出しと、対象外の文を見る
    "LICENSE": ["assets/", "EXCEPTION", "NOT covered by the MIT License", "All rights reserved"],
    "README.md": ["assets/", "All rights reserved"],
    "CONTRIBUTING.md": ["assets/", "All rights reserved"],
    "assets/LICENSE": ["All rights reserved", "MIT License の対象外"],
}

#: 語と複製の名前を探す範囲。`("heading", 語)` は見出しにその語を含む節、
#: `("line", 語)` はその語を含む最初の行から末尾まで、None は文書全体。
#: 規則の全文はモジュールの docstring
EXCEPTION_SCOPE: dict[str, tuple[str, str] | None] = {
    "LICENSE": ("line", "EXCEPTION"),
    "README.md": ("heading", "ライセンス"),
    "CONTRIBUTING.md": ("heading", "ブランド資産"),
    "assets/LICENSE": None,
}

#: 中身まで固定するシンボルの複製の SHA-256。**差し替えるときはここも同じ変更で書き換える**
#: （`shasum -a 256 <file>`）。`site/favicon.svg` は `assets/favicon.svg` との一致で見る
SYMBOL_COPY_SHA256 = {
    "site/og.png": "29f10afcf1635839be58cd148bc4a77c50237690cf1b3c0c4a68c9a2733addf2",
    "tools/og.svg": "0478f860299d5a4633c2227525770fa8d578bbf2dfae77ec3827007b3bef6cdb",
}

#: `assets/` の外にあるシンボルの複製。**ディレクトリ単位の除外では覆えない**ので、
#: 名前で書かれていなければならない
SYMBOL_COPIES = ("site/favicon.svg", "site/og.png", "tools/og.svg")
#: 複製の名前が書かれていなければならない場所
SYMBOL_COPY_DOCS = ("LICENSE", "README.md", "CONTRIBUTING.md")


class UnclosedFence(Exception):
    """コードブロックが閉じていない。どこまでが本文かを決められない。"""


#: コードブロックを開く行。バッククォートのときは、後ろにバッククォートを含まない
_FENCE_OPEN = re.compile(r" {0,3}(?:(`{3,})[^`]*|(~{3,}).*)$")


#: 字下げ 4 つ以上（またはタブ）で始まる行。字下げ形式のコードブロックとして本文から外す。
#: 入れ子の箇条書きの本文も外れるが、それは落ちる側（例外の文をそこに書くと指摘される）
_INDENTED = re.compile(r"(?: {4}| {0,3}\t)\s*\S")


def _prose_lines(raw: str) -> list[str]:
    """コードブロックの外の行だけを返す。**中の `#` を見出しにせず、中の語を数えないため。**

    閉じるのは、開いたのと同じ記号が同じ数以上並び、後ろが空白だけの行（CommonMark）。
    短い行や記号の違う行で閉じたことにすると、入れ子の例の中の見出しを本文と読む。
    字下げ形式（4 つ以上の空白かタブで始まる行）も本文から外す。
    """
    out: list[str] = []
    fence = ""  # 開いている記号の並び。空ならコードブロックの外
    for line in raw.splitlines():
        if fence:
            # タブで字下げした行では閉じない（タブは 4 桁で、字下げ 3 つまでを超える）
            closed = re.fullmatch(rf" {{0,3}}{re.escape(fence[0])}{{{len(fence)},}} *", line)
            if closed:
                fence = ""
            continue
        opened = _FENCE_OPEN.match(line)
        if opened:
            fence = opened.group(1) or opened.group(2)
            continue
        if _INDENTED.match(line):
            continue
        out.append(line)
    if fence:
        raise UnclosedFence
    return out


def _exception_texts(raw: str, scope: tuple[str, str] | None) -> list[str]:
    """例外を述べている範囲の本文を、節ごとに返す。目印が見つからなければ空。

    **節は合算しない。** 見出しに同じ語を含む節が 2 つあるとき、語が片方、複製の名前が
    もう片方にあれば、どちらを読んだ人にも除外は揃って見えない。
    コードブロックの中は範囲に入れない（例として書かれた語で通さない）。
    """
    if scope is None:
        return [raw]
    kind, word = scope
    if kind == "line":
        lines = raw.splitlines()
        start = next((i for i, line in enumerate(lines) if word in line), None)
        return [] if start is None else ["\n".join(lines[start:])]
    sections: list[list[str]] = []
    depth = 0  # 0 は節の外。節の中では、その見出しの深さ
    for line in _prose_lines(raw):
        heading = re.match(r" {0,3}(#{1,6})\s", line)
        if heading and (depth == 0 or len(heading.group(1)) <= depth):
            depth = len(heading.group(1)) if word in line else 0
            if depth:
                sections.append([])
        if depth:
            sections[-1].append(line)
    return ["\n".join(section) for section in sections]


def _missing(name: str, scoped: str, needles: list[str]) -> list[str]:
    """1 つの節に足りない語と複製の名前。"""
    # 折り返しで語の間に入る改行を吸収する
    text = " ".join(scoped.split())
    wanted = [*needles, *(SYMBOL_COPIES if name in SYMBOL_COPY_DOCS else ())]
    return [needle for needle in wanted if needle not in text]


def main() -> int:
    problems: list[str] = []
    checked = 0

    for name, needles in REQUIRED.items():
        path = QB / name
        if not path.exists():
            problems.append(f"{name} が無い")
            continue
        scope = EXCEPTION_SCOPE[name]
        try:
            sections = _exception_texts(path.read_text(encoding="utf-8"), scope)
        except UnclosedFence:
            checked += 1
            problems.append(
                f"{name} に閉じていないコードブロックがある。例外の節の範囲を決められない"
            )
            continue
        if not sections:
            checked += 1
            assert scope is not None
            problems.append(f"{name} に {scope[1]!r} を含む例外の節が無い。除外が書かれていない")
            continue
        checked += len(needles) + (len(SYMBOL_COPIES) if name in SYMBOL_COPY_DOCS else 0)
        # 1 つの節に全部揃っていれば通す。揃う節が無ければ、足りないものが最も少ない節で指摘する
        missing = min((_missing(name, section, needles) for section in sections), key=len)
        for needle in missing:
            if needle in SYMBOL_COPIES:
                problems.append(f"{name} の例外の節に {needle!r} が無い。複製が除外の外に見える")
            else:
                problems.append(
                    f"{name} の例外の節に {needle!r} が無い。除外がそこだけ効いていない"
                    "（語が節の外へ移っていないか）"
                )

    for copy in SYMBOL_COPIES:
        checked += 1
        if not (QB / copy).is_file():
            problems.append(f"{copy} が無い。文書だけが実在しないファイルを指している")
    for copy, expected_hash in SYMBOL_COPY_SHA256.items():
        path = QB / copy
        if not path.is_file():
            continue  # 無いことは上で指摘済み
        checked += 1
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            problems.append(
                f"{copy} の中身が想定の SHA-256 と違う。差し替えるなら "
                "tools/check-brand-license.py の SYMBOL_COPY_SHA256 も同じ変更で書き換える"
            )
    favicon, original = QB / "site/favicon.svg", ASSETS / "favicon.svg"
    if favicon.is_file() and original.is_file():
        checked += 1
        if favicon.read_bytes() != original.read_bytes():
            problems.append(
                "site/favicon.svg が assets/favicon.svg と一致しない。複製ではなくなっている"
            )

    # **assets/ にライセンスの無いファイルを増やさない。**
    # 除外はディレクトリ単位で書いてあるので、増えたファイルも自動で対象になる —
    # だからこそ、**何が入っているかを検査で固定する**
    if ASSETS.exists():
        found = {p.name for p in ASSETS.iterdir() if p.is_file()}
        expected = set(COPIES) | {"LICENSE"}
        checked += 1
        if found != expected:
            problems.append(
                f"assets/ の中身が想定と違う: 余分 {sorted(found - expected)} / "
                f"欠け {sorted(expected - found)}"
            )
    else:
        problems.append("assets/ が無い")

    if MASTER.exists():
        for copy_name, master_name in COPIES.items():
            checked += 1
            copy_path, master_path = ASSETS / copy_name, MASTER / master_name
            if not copy_path.exists() or not master_path.exists():
                problems.append(f"{copy_name} か {master_name} が無い")
            elif copy_path.read_bytes() != master_path.read_bytes():
                problems.append(f"{copy_name} が原本 {master_name} と一致しない")
    else:
        # **飛ばしたことは必ず出す。** 0 件と「検査していない」は違う
        print("  --  原本が無いので照合は飛ばした（CI では常にこうなる）")

    for problem in problems:
        print(f"  NG  {problem}", file=sys.stderr)
    print(f"  照合した項目: {checked} 件 / 指摘 {len(problems)} 件")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

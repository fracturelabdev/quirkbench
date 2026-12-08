"""変更されたパスが文書だけか（CI が macOS ジョブを省く条件）。

**文書を列挙し、それ以外は全部回す。** 否定形なので、新しいファイルを足しても
フィルタから漏れて「境界の検査が回らないまま緑」にはならない。
`.github/**` は文書ではない（ワークフロー自身の変更は境界の検査を無効化しうる）。
"""

from __future__ import annotations

from collections.abc import Iterable

#: リポジトリ直下の文書。`src/README.md` や `a/LICENSE` は含まない。
DOC_FILES = frozenset({"README.md", "CONTRIBUTING.md", "LICENSE"})


def is_doc(path: str) -> bool:
    return path.startswith("docs/") or path in DOC_FILES


def docs_only(paths: Iterable[str]) -> bool:
    """**空は文書だけではない。** 変更を取得できなかった場合を含むので、回す側に倒す。"""
    items = list(paths)
    return bool(items) and all(is_doc(p) for p in items)

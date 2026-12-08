#!/usr/bin/env python3
"""標準入力の NUL 区切りパス（`git diff -z`）から `docs_only=true|false` を 1 行出す。

CI の `scope` ジョブ用。**終了コードは常に 0** — 判定の結果を終了コードにすると、
失敗と「文書だけではない」が区別できなくなる。標準ライブラリだけで動く。
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from quirkbench.docsonly import docs_only


def main() -> int:
    # **パスを正規化しない。** 空白を削ると ` README.md` が `README.md` になり、
    # 文書でないファイルが文書に化ける。
    raw = sys.stdin.buffer.read()
    paths = [p.decode("utf-8", "surrogateescape") for p in raw.split(b"\0") if p]
    print(f"docs_only={'true' if docs_only(paths) else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

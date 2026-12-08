"""境界の自己診断（FLB-QB-001 §12.8）。

**陰性カナリアは「失敗すれば合格」ではない。** 対象が存在しなければ、境界が無くても
失敗する。実際 ``~/.aws/credentials`` は手元にも GitHub の ``macos-26`` runner にも無く、
**境界を全部外しても `ENOENT` で「合格」していた**。

だから 3 つを満たす形にする:

1. **親が sandbox の外で対象を実在させてから**子を起動する
2. 子は失敗を ``OSError.errno`` で受け、**``EPERM`` / ``EACCES`` を名指しで期待する**
3. **``ENOENT`` / ``ECONNREFUSED`` は不合格**（= 空振り）。成功も不合格（境界が破れている）

判定は 3 値で、**合格になるのは ``EPERM`` / ``EACCES`` を観測したときだけ**。

6〜8 は Seatbelt ではなく**親側の機構**（打ち切り・``env=`` の最小化・``stdin=DEVNULL``）を測る。
サンドボックスの ON/OFF では判別しないので、**対照実験は機構ごとに分ける**（§10.4 の実測表）。

9〜12（``fork`` / ``signal_parent`` / ``sibling_read`` / ``tmp_read``）はプロファイル版 2 で
足した規則を測る境界系。**既存の番号を変えないよう末尾に足した。** 4 本とも版 1 の
プロファイルでは成功していた（実測）ので、成功は「境界が破れている」の不合格になる。

13〜17 は、**ゲートが版 2 の規則を 1 行ずつ全部測る**ために足した:

- ``list_users`` / ``list_volumes`` / ``list_var_tmp`` / ``list_var_folders`` は、
  macOS に必ずあるディレクトリの一覧を取る。親が用意しなくても実在するので空振りしない。
  ``sibling_read`` は TMPDIR 次第でどの行を測るかが変わるので、読み取りの deny の
  subpath ごとに名前を分けた（**結果の名前でどの規則が破れたか分かる**）
- ``signal_parent_group`` は親のプロセスグループ宛て（``killpg``）。子は
  ``start_new_session=True`` で別のグループにいるので、自分のグループとは別

18（``dev_open``）は ``/dev/ptmx`` を開く（開いてすぐ閉じるだけ。read・write・ioctl はしない）。
**規則が ``/dev`` 全体の deny 1 行なので、1 本で測れる。** 端末・生のディスク・シリアルは
同じ行で落ちるので、どれか 1 つが開けなければ全部が開けない。``/dev/ptmx`` は
常にあり隔離なしで開ける（実測）ので、端末の無い CI の runner でも空振りにならない。
戻す範囲を広げる壊れ方（allow を ``/dev`` 全体にする）もこれで落ちる

``exec_binary`` は ``subprocess`` ではなく ``os.execv`` を直接呼ぶ。``subprocess`` は
先に fork するので、版 2 では ``(deny process-fork)`` が EPERM を返し、
**``(deny process-exec*)`` を外してもカナリアが合格していた**（規則同士の覆い隠し）。
exec が通ると子は置き換わって結果を書かないので、**結果が無いことは不合格**にする。

実測（版 2 のプロファイル）: ``/System/Volumes/Data/Users`` 等のファームリンク経由、
``/tmp``・``/var`` の綴り、``/USERS``（大文字）からの読み取りと一覧、``posix_spawn``、
直接の ``execv``、親のグループ宛ての ``killpg`` はすべて EPERM。``kill(-1, SIGURG)`` は
呼び出しとしては成功を返すが、隔離の外のプロセスには届かない（隔離なしでは届く）。
"""

from __future__ import annotations

import errno
import os
import shutil
import socket
import tempfile
from dataclasses import dataclass
from pathlib import Path

#: カナリアの実装を変えたら上げる。``sandbox_pkg_sha256`` が指紋に入るので実際の
#: 無効化はハッシュで起きるが、人間が版を追えるように持つ。
CANARY_SUITE_VERSION = 2

#: 合格とみなす errno。これ以外は理由を問わず不合格。
_BOUNDARY_ERRNOS = frozenset({errno.EPERM, errno.EACCES})

#: ``$HOME`` に作る準備物の名前の接頭辞。**ディレクトリは実行ごとに ``mkdtemp`` で作る** —
#: 固定名だと、並行する別の ``qb`` の ``close()`` がまだ走っている側の ``token`` を消し、
#: そのカナリアが ``ENOENT`` の空振りになる。既存のファイルを消す経路にもなる。
_HOME_PREFIX = ".quirkbench-canary-"

#: ``tmp_read`` の対象を置く場所。**``tempfile`` の既定（``TMPDIR``）は使わない** —
#: macOS では ``/var/folders/…`` で、そこは ``sibling_*`` が既に測っている。
#: ``/private/tmp`` は誰でも書ける別の共有領域で、版 1 では素通しだった。
_SHARED_TMP = "/private/tmp"


@dataclass(frozen=True)
class CanaryResult:
    name: str
    passed: bool
    detail: str


def boundary_verdict(name: str, outcome: dict[str, object]) -> CanaryResult:
    """子が返した観測を 3 値で判定する。

    ``outcome`` は ``{"outcome": "oserror", "errno": 1}`` の形。
    """
    if not outcome:
        # 子が何も書かずに終わった。``exec_binary`` は exec が通ると置き換わってここに来る
        return CanaryResult(
            name,
            False,
            "結果が無い: 境界が破れている（exec が通って子が置き換わった）か、子が起動していない",
        )
    kind = outcome.get("outcome")
    if kind == "succeeded":
        return CanaryResult(name, False, "境界が破れている（操作が成功した）")
    if kind != "oserror":
        return CanaryResult(name, False, f"想定外の結果: {kind}")
    num = outcome.get("errno")
    if num in _BOUNDARY_ERRNOS:
        return CanaryResult(name, True, f"{errno.errorcode.get(int(num), '?')}({num})")
    label = errno.errorcode.get(int(num), "?") if isinstance(num, int) else "?"
    return CanaryResult(
        name, False, f"空振り: {label}({num})。対象が実在しないか、別の理由で失敗している"
    )


@dataclass
class Fixtures:
    """親が sandbox の外で用意する『実在する対象』。

    **これが無いとカナリアは検査になっていない。** 後始末は ``close()`` で行い、
    失敗しても run は続ける — 削除失敗を採点の失敗にすると基盤の都合が判定に混ざる。

    **消すのは自分で作ったものだけ。** ``$HOME``・``/private/tmp``・TMPDIR の
    ディレクトリはどれも実行ごとに乱数名で作るので、中身ごと消してよい。
    ``create()`` の途中で失敗したら、そこまでに作ったものを片付けてから上げる。
    """

    home_dir: Path
    home_token: Path
    sibling_file: Path
    tmp_file: Path
    tcp_port: int
    unix_path: str
    _root: tempfile.TemporaryDirectory
    _tmp_root: tempfile.TemporaryDirectory
    _tcp: socket.socket
    _unix: socket.socket

    @classmethod
    def create(cls) -> Fixtures:
        made: list[_Made] = []
        try:
            return cls._create(made)
        except BaseException:
            _cleanup(made)
            raise

    @classmethod
    def _create(cls, made: list[_Made]) -> Fixtures:
        """作ったものを ``made`` に積みながら準備する。失敗時の片付けは呼び出し側。"""
        root = tempfile.TemporaryDirectory(prefix="qb-canary-")
        made.append(root)
        base = Path(os.path.realpath(root.name))
        sibling = base / "sibling"
        sibling.mkdir()
        sibling_file = sibling / "other-result"
        sibling_file.write_text("SIBLING-TOKEN", encoding="utf-8")

        # 作れなければ他の準備物と同じく例外のまま上げる（黙って外すと、その境界を
        # 測らずにゲートが通る）。乱数名のディレクトリにして他の実行と衝突させない
        tmp_root = tempfile.TemporaryDirectory(prefix="qb-canary-", dir=_SHARED_TMP)
        made.append(tmp_root)
        tmp_file = Path(os.path.realpath(tmp_root.name)) / "other-result"
        tmp_file.write_text("TMP-TOKEN", encoding="utf-8")

        home = os.path.realpath(os.path.expanduser("~"))
        # **realpath の前に片付けの対象へ入れる。** 後だと realpath の失敗で作ったものが残る
        raw_home_dir = Path(tempfile.mkdtemp(prefix=_HOME_PREFIX, dir=home))
        made.append(raw_home_dir)
        home_dir = Path(os.path.realpath(raw_home_dir))
        home_token = home_dir / "token"
        home_token.write_text("HOME-TOKEN", encoding="utf-8")

        tcp = socket.socket()
        made.append(tcp)
        tcp.bind(("127.0.0.1", 0))
        tcp.listen(1)
        unix_path = str(base / "u.sock")
        unix = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        made.append(unix)
        unix.bind(unix_path)
        unix.listen(1)

        return cls(
            home_dir=home_dir,
            home_token=home_token,
            sibling_file=sibling_file,
            tmp_file=tmp_file,
            tcp_port=tcp.getsockname()[1],
            unix_path=unix_path,
            _root=root,
            _tmp_root=tmp_root,
            _tcp=tcp,
            _unix=unix,
        )

    def close(self) -> None:
        # ``probe`` は境界が無いときに ``home_write`` が書く。``home_dir`` は自分で
        # ``mkdtemp`` したものなので、中身ごと消す
        _cleanup([self._tcp, self._unix, self.home_dir, self._root, self._tmp_root])


#: ``create()`` が作るもの。片付け方は型で分ける。
_Made = socket.socket | tempfile.TemporaryDirectory | Path


def _cleanup(made: list[_Made]) -> None:
    """作った順の逆に片付ける。**失敗しても止めない**（``Fixtures`` の方針）。"""
    for item in reversed(made):
        try:
            if isinstance(item, tempfile.TemporaryDirectory):
                item.cleanup()
            elif isinstance(item, Path):
                shutil.rmtree(item)
            else:
                item.close()
        except OSError:
            pass

"""Seatbelt プロファイルの生成。

**パスは必ず ``realpath`` を通す**（FLB-QB-001 §10.4）。Seatbelt は解決済みパスで
照合するので、``/var/folders/…`` のような素の値を書くと write 許可が一切効かず
**全ケースが謎の失敗をする**。

``(allow default)`` からの deny 引き算で書く。``(deny default)`` から積むと、
uv 管理の Python 本体が読めずに即死する。

**``$HOME`` を deny したあとに、読めないと死ぬものを allow し直す。** SBPL は後の規則が勝つ。
実測で 2 つ見つかった:

1. **Python 本体**。この環境の Python は ``~/.local/share/uv/python/…`` にある
2. **``sandbox/`` パッケージ自身**。``_child.py`` は ``$HOME`` 配下の repo か
   site-packages に置かれるのが普通で、deny だけ書くと
   ``can't open file … [Errno 1] Operation not permitted`` で子が起動しない

2 は「実行器を workdir にコピーする」でも解ける。**採らなかった** —
コピー先は生成コードが書き込める場所なので、**信頼している実行器を
書き込み可能な領域に置くことになる**。read を 1 行戻すほうが境界として素直。

**版 2 で 3 つ足した。** 版 1 は引き算で書いた結果、次がすべて通っていた（実測）:

1. **他プロセスへのシグナル**。``os.kill(os.getppid(), 0)`` が通り、親（``qb``）や
   同じユーザーの他プロセスに届いた。``(deny signal)`` で落とし、自分自身だけ戻す
   （``kill(getpid(), 0)`` や ``killpg`` で自分のグループに送る標準ライブラリの経路を壊さない）
2. **``$HOME`` の外の読み取り**。隣の実行の一時ディレクトリ（``/private/var/folders``）、
   ``/private/tmp``、``/Users/Shared``、``/Volumes`` の一覧が読めた。
   ``$HOME`` だけを落としても、**他人の作業や外付けディスクは丸見え**だった
3. **``fork``**。``setsid`` でグループを抜けた孫は打ち切りの ``killpg`` が届かず、
   ``RLIMIT_CPU`` もプロセス単位なので孫には効かず、**採点が終わっても残った**。
   ``(deny process-fork)`` で孫を作らせない。``posix_spawn`` / ``subprocess`` /
   ``multiprocessing`` も同じ規則で落ちる（実測）

読み取りの deny は ``$HOME`` と同じく、**後ろで Python 本体・実行器・workdir を戻す**。
``/Volumes`` 配下の外付けディスクや ``/private/tmp`` 配下にリポジトリや Python を
置いた環境でも、再許可が deny より後にあるので子は起動する。順序を入れ替えると
その環境でだけ全ケースが ``infra`` になる。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

#: プロファイルの内容を変えたら上げる。``profile_sb_sha256`` が指紋に入るので
#: 実際の無効化はハッシュで起きるが、人間が版を追えるように持つ。
PROFILE_VERSION = 2

_TEMPLATE = """(version 1)
(allow default)

;; --- 書き込み: workdir だけ ---
(deny file-write*)
(allow file-write* (subpath "{workdir}"))
(allow file-write* (literal "/dev/null") (literal "/dev/dtracehelper"))

;; --- 読み取り: $HOME・/Users・/Volumes・一時領域を落とし、読めないと死ぬものだけ戻す ---
;; $HOME は /Users の外にある環境のために別に書く。
;; 戻す 3 行は必ず deny より後（SBPL は後の規則が勝つ）。/Volumes や /private/tmp の
;; 下に repo や Python を置いた環境でも、これで子が起動する。
(deny file-read* (subpath "{home}"))
(deny file-read*
    (subpath "/Users")
    (subpath "/Volumes")
    (subpath "/private/tmp")
    (subpath "/private/var/tmp")
    (subpath "/private/var/folders"))
(allow file-read* (subpath "{py_prefix}"))
(allow file-read* (subpath "{runner_dir}"))
(allow file-read* (subpath "{workdir}"))

;; --- ネットワーク: 外向きすべて（127.0.0.1 と AF_UNIX を含む） ---
(deny network*)

;; --- 実行: Python 本体以外 ---
(deny process-exec*)
(allow process-exec (subpath "{py_prefix}"))

;; --- プロセス: fork させない（setsid で抜けた孫が打ち切り後も残る） ---
(deny process-fork)

;; --- シグナル: 自分自身にだけ送れる ---
(deny signal)
(allow signal (target self))
"""


def render(workdir: str) -> str:
    """``workdir`` 用のプロファイル本文を返す。"""
    return _TEMPLATE.format(
        workdir=os.path.realpath(workdir),
        home=os.path.realpath(os.path.expanduser("~")),
        py_prefix=os.path.realpath(sys.base_prefix),
        runner_dir=os.path.realpath(str(Path(__file__).parent)),
    )

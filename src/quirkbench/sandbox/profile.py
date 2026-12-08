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
   同じユーザーの他プロセスに届いた。``(deny signal)`` で落とす。
   ``(allow signal (target self))`` も書いているが、**この行は自分自身宛てを守っていない** —
   外しても ``kill(getpid(), 0)``・``kill(0, 0)``・``killpg(<自分のグループ>, 0)`` は通る
   （実測。この OS では自分自身へのシグナルは規則で判定されない）。害は無く、OS の版で
   挙動が変わったときに標準ライブラリの経路を壊さない保険として残す
2. **``$HOME`` の外の読み取り**。隣の実行の一時ディレクトリ（``/private/var/folders``）、
   ``/private/tmp``、``/Users/Shared``、``/Volumes`` の一覧が読めた。
   ``$HOME`` だけを落としても、**他人の作業や外付けディスクは丸見え**だった
3. **``fork``**。``setsid`` でグループを抜けた孫は打ち切りの ``killpg`` が届かず、
   ``RLIMIT_CPU`` もプロセス単位なので孫には効かず、**採点が終わっても残った**。
   ``(deny process-fork)`` で孫を作らせない。``posix_spawn`` / ``subprocess`` /
   ``multiprocessing`` も同じ規則で落ちる（実測）

4. **デバイス**。自分の ``/dev/ttys*``（他の端末）・``/dev/ptmx``・``/dev/console`` を
   開けた。端末を名指しで落としても、利用者が読める生のディスク（マウント中の
   ディスクイメージの ``/dev/disk*``。**``/Volumes`` の拒否を迂回して中身を読める**）と
   シリアル（``/dev/cu.debug-console``）が開けた（実測）。名指しでは追いつかないので、
   **``/dev`` 全体を読み書きとも落とし、後ろで要るものだけ戻す**

戻すのは ``/dev/null``（読み書き）・``/dev/urandom``・``/dev/random``・``/dev/zero``
（読み取り）・``/dev/dtracehelper``（読み書き。版 1 と同じ）・``/dev/fd`` と ``/dev/stdin`` 等の
symlink（読み取り）。**実測では、どれも戻さなくても起動・標準ライブラリの import・
``os.urandom``・``random``・``secrets``・``tempfile``・標準出力は通る**（乱数はシステムコール、
標準入出力は継承した fd で、パスを開かない）。戻すのは、生成コードがパスで開く
正当な使い方（``open(os.devnull, "w")`` など）を落とさないため。

- ``/dev/stdin`` は ``fd/0`` への symlink で、symlink 自身と ``/dev/fd`` の両方を戻さないと
  開けない（実測）
- ``/dev/fd/N``・``/dev/stdout``・``/dev/stderr`` を**書き込みで開き直す**のは、版 1 と同じく
  拒否のまま。標準出力は継承した fd に書けるので要らない。強化の変更で既存の拒否を緩めない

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

;; --- 書き込み: workdir だけ（/dev の分は下のデバイスの節でだけ戻す） ---
(deny file-write*)
(allow file-write* (subpath "{workdir}"))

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

;; --- デバイス: /dev 全体を読み書きとも落とし、要るものだけ戻す ---
;; 端末・生のディスク・シリアルを名指しでは追いきれない。戻す行は必ず deny より後
;; （SBPL は後の規則が勝つ）。/dev への書き込みの許可はここにだけ書く
(deny file-read* file-write* (subpath "/dev"))
(allow file-read* file-write* (literal "/dev/null") (literal "/dev/dtracehelper"))
(allow file-read* (literal "/dev/urandom") (literal "/dev/random") (literal "/dev/zero"))
(allow file-read*
    (subpath "/dev/fd")
    (literal "/dev/stdin")
    (literal "/dev/stdout")
    (literal "/dev/stderr"))

;; --- ネットワーク: 外向きすべて（127.0.0.1 と AF_UNIX を含む） ---
(deny network*)

;; --- 実行: Python 本体以外 ---
(deny process-exec*)
(allow process-exec (subpath "{py_prefix}"))

;; --- プロセス: fork させない（setsid で抜けた孫が打ち切り後も残る） ---
(deny process-fork)

;; --- シグナル: 他プロセス宛てを落とす ---
;; 自分自身宛ては、この OS ではこの allow が無くても通る（実測）。保険として残す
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

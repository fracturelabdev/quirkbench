"""次元固有の採点。**`Parsed` しか見ない**（生テキストに触れない）。

scorer は失敗型の語彙を持たない。`failures.py` の語彙のタグを append するだけ。

``SCORER_VERSION`` は**既存の採点結果が変わるときだけ**上げる。
**次元を足しただけでは上げない** — 上げると既存の全行が同じ値のまま再採点され、
「scorer を直したら結果がどう動いたか」を追うための版番号が、
動いていない差分で埋まる（S4 で `ideate` を足したときの判断・§13）。再採点は `scores.jsonl` への
追記だけで行い、レポートは gen_id ごとに version 最大の行を採るので、
**過去の採点も残り「scorer を直したら結果がどう動いたか」がそのまま追える**。
これは癖のプロファイリングという目的そのものに効く（FLB-QB-001 §10.2）。

**dispatch は `Protocol` で型づける**（§12.10）。手書きの ``Callable`` 注釈だと、
mypy が照合するのは*注釈と実シグネチャの整合*だけで、**注釈を緩めれば静かに検査が消える**。
``executor`` をキーワード必須で持つ ``Scorer`` にして初めて
「``executor`` を受け取らない関数は registry に入らない」が型で言える。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..cases import Case
from ..embed import Embedder
from ..parse import Parsed

#: S6 で 3 → `ideate` の被覆照合が大文字小文字を畳むようになり、
#: **既存の英語ケースの採点結果が変わる**（§15.7）。
#: 4 → 被覆の語を語の境界で照合し（`fee` が `coffee` に当たらない）、数値の
#: ハイフンを負号にしない（`2024-05-17`）・U+2212 を負号に読む。既存の採点結果が変わる（#11）
SCORER_VERSION = 4


@dataclass(frozen=True)
class ScoreResult:
    """採点 1 件。``score`` は 0.0〜1.0。"""

    score: float
    sub_metrics: dict[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    applicable: tuple[str, ...] = ()


class Executor(Protocol):
    """生成コードを隔離して実行するもの（``sandbox.SandboxExecutor`` か、テストの stub）。

    **採点器はサンドボックスを直接 import しない。** ここを必須引数で受け取ることで、
    「境界を通さずに実行する」経路を型で作れなくする。
    """

    @property
    def sandbox_applied(self) -> bool: ...

    def run(
        self,
        *,
        payload: str,
        check_source: str,
        entry_point: str,
        timeout_seconds: int,
        check_hash: str = "",
    ) -> Any:
        """``check_hash`` は**キャッシュ層だけが読む**。実行そのものには使わない。

        ``**kwargs`` の逃げ道を作らない。作ると「何を渡してもよい」ことになり、
        引数を 1 つ足したときに受け取り側の実装漏れを型が捕まえられなくなる —
        それは ``Callable`` に戻したのと同じ（§12.10）。
        """
        ...


class Scorer(Protocol):
    """採点器のシグネチャ。依存は**キーワード必須**で、既定値を持たない。

    **2 つ目の依存（``embedder``）を並べたのは意図的**（§13.6）。
    `Deps` のような入れ物にまとめるのは 2 個では先回りの抽象で、
    §10.1a の「消費者を名指しできないものは足さない」に反する。

    **引き金: 3 つ目の依存が来たら `Deps` にまとめる。** ここに書いておかないと、
    4 個まで並んでから気づくことになる。
    """

    def __call__(
        self,
        parsed: Parsed,
        case: Case,
        *,
        executor: Executor | None,
        embedder: Embedder | None,
    ) -> ScoreResult: ...


class ScorerNotImplemented(NotImplementedError):
    """その ``score.kind`` の採点器がまだ無い。段階的に実装するため例外にする。"""


class InfraFailure(RuntimeError):
    """実行器が基盤失敗（``verdict: "infra"``・子が起動しなかった等）を返した。

    **0 点の ``ScoreResult`` にしない。** 基盤失敗は母数外（§12.6）で、行にすると
    次回は採点済みとして飛ばされ、レポートでは「モデルが書けなかった」になる。
    ``execcache`` が基盤失敗をキャッシュしないのと同じ理由で、採点側も固定しない。
    """


def is_infra_score_row(row: dict[str, Any]) -> bool:
    """基盤失敗が 0 点の行として書かれたものか（`sub_metrics.verdict == "infra"`）。

    `InfraFailure` の修正は**新しく書く行にしか効かない**。修正前の run には
    この形の行が残っており、`score_run` は採点済みとして飛ばし、レポートは 0 点として拾う。
    **`SCORER_VERSION` を上げて解決しない**: 基盤が壊れたままだと新しい行は書かれず、
    古い 0 点行が最大版として拾われ続ける。行を無いものとして扱う側で直す。
    """
    sub = row.get("sub_metrics")
    return isinstance(sub, dict) and sub.get("verdict") == "infra"


class ExecutorRequired(RuntimeError):
    """実行採点なのに実行器が渡されていない。

    **既定値で直接実行に落とさない。** ``executor=None → 直接実行`` のフォールバックは、
    境界を消す最短経路になる（§12.10）。
    """


class EmbedderRequired(RuntimeError):
    """代理指標の採点なのに埋め込み器が渡されていない。

    **既定値でローカル計算に落とさない**（§13.6）。落とすと、埋め込みモデル
    無しでもそれらしい数字が出る経路ができ、**多様性を測っていない run が
    測ったものと同じ形で並ぶ**。``ExecutorRequired`` と同型。
    """


def _registry() -> dict[str, Scorer]:
    from .answer import score_exact, score_numeric
    from .code_gen import score_pytest
    from .extract import score_json_keys
    from .ideate import score_ideate
    from .instruct import score_json_schema

    return {
        "json_schema": score_json_schema,
        "json_keys": score_json_keys,
        "pytest": score_pytest,
        "ideate": score_ideate,
        "exact": score_exact,
        "numeric": score_numeric,
    }


def score(
    parsed: Parsed,
    case: Case,
    *,
    executor: Executor | None = None,
    embedder: Embedder | None = None,
) -> ScoreResult:
    kind = case.score["kind"]
    scorer = _registry().get(kind)
    if scorer is None:
        raise ScorerNotImplemented(kind)
    return scorer(parsed, case, executor=executor, embedder=embedder)

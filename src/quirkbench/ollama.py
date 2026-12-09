"""Ollama クライアント。

**HTTP を行うのはこのモジュールだけ。** 依存を増やさないため stdlib の urllib を使う。

``num_ctx`` の実効値は API から読めない（``/api/show`` が返すのはモデルアーキテクチャの
最大長であって、その呼び出しで実際に使われた値ではない）。したがって
**呼び出し側が必ず ``num_ctx`` を明示する**。曖昧さを残さないための設計判断であり、
これを守らないと longctx の結果が解釈できなくなる。
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_HOST = "http://127.0.0.1:11434"


class OllamaError(RuntimeError):
    """Ollama への呼び出しが最終的に失敗した。"""


class PromptTooLong(OllamaError):
    """プロンプトが ``num_ctx`` に収まらないとサーバが拒否した（``truncate: false`` の結果）。

    **判定はサーバの本文の文字列照合**（``_CONTEXT_REJECTION``）。Ollama が文言を変えると
    照合が外れ、通常の ``OllamaError`` として生成失敗の行に残る。その場合も
    ``qb run`` は終了コード 1 で終わるので、黙って通ることはない（切り詰めが
    素通りするわけではない）。
    """


#: Ollama 0.40.19 の実測: ``{"error":"request (6789 tokens) exceeds the available
#: context size (4096 tokens), try increasing it"}``（HTTP 400）
_CONTEXT_REJECTION = "exceeds the available context size"


def tag_of(model: str) -> str | None:
    """モデル名のタグ（``:`` の後ろ）。無ければ None。**見るのは最後の ``/`` より後ろだけ。**

    ``registry.example:5000/model`` の ``:5000`` はレジストリのポートで、タグではない。
    """
    last = model.rsplit("/", 1)[-1]
    return last.split(":", 1)[1] if ":" in last else None


def has_tag(model: str) -> bool:
    """モデル名にタグが付いているか（判定は ``tag_of`` と同じ）。"""
    return tag_of(model) is not None


@dataclass(frozen=True)
class ModelInfo:
    """1 モデルの同定情報。digest は ``/api/tags`` 由来（``/api/show`` は返さない）。"""

    name: str
    digest: str
    parameter_size: str
    quantization_level: str
    family: str
    max_context: int | None


class Ollama:
    def __init__(
        self,
        host: str = DEFAULT_HOST,
        *,
        timeout: float = 600.0,
        retries: int = 2,
        backoff: float = 2.0,
    ) -> None:
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff

    # ------------------------------------------------------------------ HTTP

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self.host + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data else {}

        last: Exception | None = None
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(url, data=data, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as exc:
                # 4xx はこちらの誤りなので、繰り返しても直らない
                if 400 <= exc.code < 500:
                    body = exc.read()
                    message = f"{path} -> HTTP {exc.code}: {body[:200]!r}"
                    if path == "/api/generate" and _CONTEXT_REJECTION.encode() in body:
                        raise PromptTooLong(message) from exc
                    raise OllamaError(message) from exc
                last = exc
            except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
                # urlopen は応答の読み取り中の切断（RemoteDisconnected / ConnectionResetError /
                # IncompleteRead）を URLError に包まない。URLError・TimeoutError は OSError の
                # 子。HTTPError も OSError の子なので、上の節が先に来る順序を保つこと
                last = exc
            if attempt < self.retries:
                time.sleep(self.backoff * (attempt + 1))
        raise OllamaError(f"{path} が {self.retries + 1} 回失敗した: {last!r}") from last

    # ----------------------------------------------------------------- 情報系

    def version(self) -> str:
        return str(self._request("/api/version")["version"])

    def tags(self) -> list[dict[str, Any]]:
        return list(self._request("/api/tags")["models"])

    def show(self, model: str) -> dict[str, Any]:
        return self._request("/api/show", {"model": model})

    def model_info(self, model: str) -> ModelInfo:
        """digest（/api/tags）と諸元（/api/show）を 1 つにまとめて返す。

        **タグを省いた名前を ``:latest`` として解決する。** ollama 自身の規約で、
        ``/api/generate`` と ``/api/embed`` は ``bge-m3`` を受け付けるが
        ``/api/tags`` は ``bge-m3:latest`` としか名乗らない。解決しないと、
        **生成は通るのに digest だけ引けない**という形で落ちる（S4 で実際に踏んだ）。

        返す ``name`` は**解決後の名前**にする。``bge-m3`` と ``bge-m3:latest`` が
        別の名前のまま指紋に入ると、同じモデルが書き方だけで別キーになる（§13.5）。
        """
        candidates = [model] if has_tag(model) else [model, f"{model}:latest"]
        resolved = ""
        digest = ""
        for entry in self.tags():
            names = {str(entry.get("model", "")), str(entry.get("name", ""))}
            hit = next((c for c in candidates if c in names), None)
            if hit is not None:
                resolved = hit
                digest = str(entry.get("digest", ""))
                break
        if not digest:
            raise OllamaError(
                f"モデル {model!r} が /api/tags に見つからない。ollama pull は済んでいるか"
            )
        model = resolved

        shown = self.show(model)
        details = shown.get("details") or {}
        info = shown.get("model_info") or {}
        max_context = next((int(v) for k, v in info.items() if k.endswith(".context_length")), None)
        return ModelInfo(
            name=model,
            digest=digest,
            parameter_size=str(details.get("parameter_size", "")),
            quantization_level=str(details.get("quantization_level", "")),
            family=str(details.get("family", "")),
            max_context=max_context,
        )

    # ----------------------------------------------------------------- 生成系

    def generate(self, model: str, prompt: str, options: dict[str, Any]) -> dict[str, Any]:
        """1 回の生成。``options`` には ``num_ctx`` を必ず含めること。"""
        if "num_ctx" not in options:
            raise ValueError("options に num_ctx が無い。実効値が記録できなくなるため必須")
        return self._request(
            "/api/generate",
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                # **リクエストの最上位**（options の中ではない）。収まらないプロンプトを
                # 黙って切り詰めさせず 400 で拒否させる。options に入れないので
                # options_hash が変わらず、既存 run の再開に影響しない
                "truncate": False,
                "options": dict(options),
            },
        )

    def embed(self, model: str, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []
        return list(self._request("/api/embed", {"model": model, "input": inputs})["embeddings"])

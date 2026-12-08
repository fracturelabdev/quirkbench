"""HTTP 層。リトライすべき失敗としてはいけない失敗を分ける。"""

import http.client
import io
import json
import urllib.error

import pytest

from quirkbench.ollama import Ollama, OllamaError, PromptTooLong, has_tag


class _Response:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode()

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch_urlopen(monkeypatch, behaviour):
    calls = {"n": 0}

    def fake(request, timeout=None):
        calls["n"] += 1
        return behaviour(calls["n"])

    monkeypatch.setattr("quirkbench.ollama.urllib.request.urlopen", fake)
    return calls


def test_retries_transient_failure(monkeypatch):
    def behaviour(n):
        if n < 3:
            raise urllib.error.URLError("refused")
        return _Response({"version": "1.2.3"})

    calls = _patch_urlopen(monkeypatch, behaviour)
    assert Ollama(retries=2, backoff=0).version() == "1.2.3"
    assert calls["n"] == 3


def test_gives_up_after_retries(monkeypatch):
    _patch_urlopen(monkeypatch, lambda n: (_ for _ in ()).throw(urllib.error.URLError("down")))
    with pytest.raises(OllamaError):
        Ollama(retries=1, backoff=0).version()


#: urlopen は応答の読み取り中の切断を URLError に包まない（A9）
_DISCONNECTS = [
    pytest.param(lambda: http.client.RemoteDisconnected("closed"), id="RemoteDisconnected"),
    pytest.param(lambda: ConnectionResetError("reset"), id="ConnectionResetError"),
    pytest.param(lambda: http.client.IncompleteRead(b"par"), id="IncompleteRead"),
]


@pytest.mark.parametrize("make", _DISCONNECTS)
def test_retries_connection_drop_then_succeeds(monkeypatch, make):
    def behaviour(n):
        if n == 1:
            raise make()
        return _Response({"version": "1.2.3"})

    calls = _patch_urlopen(monkeypatch, behaviour)
    assert Ollama(retries=2, backoff=0).version() == "1.2.3"
    assert calls["n"] == 2


@pytest.mark.parametrize("make", _DISCONNECTS)
def test_connection_drop_every_time_is_ollama_error(monkeypatch, make):
    def behaviour(n):
        raise make()

    calls = _patch_urlopen(monkeypatch, behaviour)
    with pytest.raises(OllamaError):
        Ollama(retries=2, backoff=0).version()
    assert calls["n"] == 3


def test_client_error_is_not_retried(monkeypatch):
    """4xx はこちらの誤りなので、繰り返しても直らない。無駄に待たない。"""

    def behaviour(n):
        raise urllib.error.HTTPError("u", 404, "nope", {}, None)

    calls = _patch_urlopen(monkeypatch, behaviour)
    with pytest.raises(OllamaError):
        Ollama(retries=3, backoff=0).version()
    assert calls["n"] == 1


def test_generate_requires_num_ctx():
    """実効値が記録できないと longctx の結果が解釈できなくなる。"""
    with pytest.raises(ValueError, match="num_ctx"):
        Ollama().generate("m", "p", {"temperature": 0})


def test_embed_short_circuits_on_empty_input(monkeypatch):
    calls = _patch_urlopen(monkeypatch, lambda n: _Response({"embeddings": []}))
    assert Ollama().embed("bge-m3", []) == []
    assert calls["n"] == 0


def test_model_info_combines_tags_and_show(monkeypatch):
    """digest は /api/tags にしかなく、context_length は /api/show にしかない。"""

    def behaviour(n):
        if n == 1:
            return _Response({"models": [{"model": "m", "digest": "abc"}]})
        return _Response(
            {
                "details": {
                    "parameter_size": "1.5B",
                    "quantization_level": "Q4",
                    "family": "qwen2",
                },
                "model_info": {"qwen2.context_length": 32768},
            }
        )

    _patch_urlopen(monkeypatch, behaviour)
    info = Ollama().model_info("m")
    assert (info.digest, info.max_context, info.parameter_size) == ("abc", 32768, "1.5B")


@pytest.mark.parametrize(
    ("name", "tagged"),
    [
        ("llama3.2", False),
        ("llama3.2:3b", True),
        ("hf.co/user/model", False),
        ("hf.co/user/model:Q4_K_M", True),
        ("registry.example:5000/model", False),
        ("registry.example:5000/model:latest", True),
    ],
)
def test_has_tag_looks_only_after_the_last_slash(name, tagged):
    """``registry.example:5000/model`` の ``:5000`` はポートで、タグではない。"""
    assert has_tag(name) is tagged


def test_model_info_resolves_a_registry_name_with_a_port_to_latest(monkeypatch):
    def behaviour(n):
        if n == 1:
            return _Response(
                {"models": [{"model": "registry.example:5000/model:latest", "digest": "abc"}]}
            )
        return _Response({"details": {}, "model_info": {}})

    _patch_urlopen(monkeypatch, behaviour)
    info = Ollama().model_info("registry.example:5000/model")
    assert (info.name, info.digest) == ("registry.example:5000/model:latest", "abc")


def test_unknown_model_is_rejected(monkeypatch):
    _patch_urlopen(monkeypatch, lambda n: _Response({"models": []}))
    with pytest.raises(OllamaError, match="pull"):
        Ollama().model_info("missing")


# ------------------------- プロンプトの切り詰めを禁じる（A3）


def _http_error(code: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(body.encode()))  # type: ignore[arg-type]


def test_generate_forbids_truncation_at_top_level(monkeypatch):
    """``truncate: false`` は options の外。options_hash を変えず、既存 run の再開に影響しない。"""
    sent: list[dict] = []

    def fake(request, timeout=None):
        sent.append(json.loads(request.data))
        return _Response({"response": "x"})

    monkeypatch.setattr("quirkbench.ollama.urllib.request.urlopen", fake)
    Ollama().generate("m", "p", {"num_ctx": 4096})
    assert sent[0]["truncate"] is False
    assert "truncate" not in sent[0]["options"]


def test_prompt_too_long_is_raised_for_context_rejection(monkeypatch):
    body = (
        '{"error":"request (6789 tokens) exceeds the available context size '
        '(4096 tokens), try increasing it"}'
    )

    def behaviour(n):
        raise _http_error(400, body)

    calls = _patch_urlopen(monkeypatch, behaviour)
    with pytest.raises(PromptTooLong, match="exceeds the available context size"):
        Ollama(retries=3, backoff=0).generate("m", "p", {"num_ctx": 4096})
    assert calls["n"] == 1


def test_other_client_errors_are_plain_ollama_errors(monkeypatch):
    def behaviour(n):
        raise _http_error(400, '{"error":"invalid option"}')

    _patch_urlopen(monkeypatch, behaviour)
    with pytest.raises(OllamaError) as info:
        Ollama(backoff=0).generate("m", "p", {"num_ctx": 4096})
    assert not isinstance(info.value, PromptTooLong)


def test_context_message_on_other_path_is_not_prompt_too_long(monkeypatch):
    """/api/generate 以外では当該本文でも PromptTooLong にしない。"""

    def behaviour(n):
        raise _http_error(400, "exceeds the available context size")

    _patch_urlopen(monkeypatch, behaviour)
    with pytest.raises(OllamaError) as info:
        Ollama(backoff=0).embed("m", ["x"])
    assert not isinstance(info.value, PromptTooLong)

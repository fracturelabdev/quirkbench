"""resume の分岐そのものを守る。手動実行だけに頼らない。"""

import dataclasses
from pathlib import Path

import pytest

from quirkbench.cases import parse_case
from quirkbench.ollama import ModelInfo, OllamaError, PromptTooLong
from quirkbench.runner import ContextOverflow, DigestDrift, run
from quirkbench.store import RunStore

CASE = parse_case(
    {
        "id": "a",
        "dim": "reason",
        "task": "t",
        "lang": "ja",
        "prompt": "p",
        "score": {"kind": "exact"},
    },
    Path("a.yaml"),
)


class FakeOllama:
    """Ollama の代わり。生成回数を数えるためだけに存在する。"""

    def __init__(self, digest="d1"):
        self.digest = digest
        self.generated = 0

    def version(self):
        return "0.0.0-fake"

    def model_info(self, model):
        return ModelInfo(model, self.digest, "1.5B", "Q4", "qwen2", 32768)

    def generate(self, model, prompt, options):
        self.generated += 1
        return {
            "response": f"out-{options['seed']}",
            "done_reason": "stop",
            "load_duration": 1,
            "prompt_eval_count": 2,
            "prompt_eval_duration": 3,
            "eval_count": 4,
            "eval_duration": 5,
            "total_duration": 6,
        }


def _run(tmp_path, client, **kwargs):
    with RunStore(tmp_path, "r") as store:
        return run(
            store=store,
            client=client,
            cases=[CASE],
            models=["m"],
            report=lambda _msg: None,
            **kwargs,
        )


def test_first_run_generates_everything(tmp_path: Path):
    client = FakeOllama()
    progress = _run(tmp_path, client, repeats=3)
    assert (progress.generated, progress.skipped, client.generated) == (3, 0, 3)


def test_resume_skips_completed_work(tmp_path: Path):
    """ここが壊れると、再開のたびに数時間分を回し直す。"""
    _run(tmp_path, FakeOllama(), repeats=3)
    client = FakeOllama()
    progress = _run(tmp_path, client, repeats=3)
    assert (progress.generated, progress.skipped, client.generated) == (0, 3, 0)


def test_resume_generates_only_the_new_repeats(tmp_path: Path):
    _run(tmp_path, FakeOllama(), repeats=3)
    client = FakeOllama()
    progress = _run(tmp_path, client, repeats=5)
    assert (progress.generated, progress.skipped, client.generated) == (2, 3, 2)


def test_failed_generation_is_retried_next_time(tmp_path: Path):
    """失敗を完了扱いにすると永久に再試行されなくなる。"""
    from quirkbench.ollama import OllamaError

    class Failing(FakeOllama):
        def generate(self, model, prompt, options):
            raise OllamaError("boom")

    first = _run(tmp_path, Failing(), repeats=2)
    assert (first.generated, first.failed) == (0, 2)
    client = FakeOllama()
    second = _run(tmp_path, client, repeats=2)
    assert (second.generated, client.generated) == (2, 2)


def test_digest_drift_aborts_by_default(tmp_path: Path):
    """黙って回し直すのも、黙って混ぜるのも駄目。"""
    _run(tmp_path, FakeOllama(digest="d1"), repeats=1)
    with pytest.raises(DigestDrift, match="allow-digest-drift"):
        _run(tmp_path, FakeOllama(digest="d2"), repeats=1)


def test_digest_drift_can_be_allowed_explicitly(tmp_path: Path):
    _run(tmp_path, FakeOllama(digest="d1"), repeats=1)
    progress = _run(tmp_path, FakeOllama(digest="d2"), repeats=1, allow_digest_drift=True)
    assert progress.generated == 1


def test_recorded_row_carries_reproduction_fields(tmp_path: Path):
    """後から数字を引用できるだけの情報が各行に残っていること。"""
    _run(tmp_path, FakeOllama(), repeats=1)
    rows, _ = RunStore(tmp_path, "r").generations()
    required = {
        "model_digest",
        "ollama_version",
        "num_ctx",
        "max_context",
        "options_hash",
        "seed",
        "quantization_level",
        "done_reason",
        "load_duration_ns",
        "eval_count",
    }
    assert required <= set(rows[0])


def test_prompt_body_is_not_duplicated_into_generations(tmp_path: Path):
    """longctx で 100MB 級に膨らむのを避けるため、本文は prompts.jsonl にだけ置く。"""
    _run(tmp_path, FakeOllama(), repeats=2)
    rows, _ = RunStore(tmp_path, "r").generations()
    assert "prompt" not in rows[0]
    assert rows[0]["prompt_hash"] == CASE.prompt_hash


# ------------------------- プロンプトの切り詰め検出（FLB-QB-001 §15.2）


class OverflowingOllama(FakeOllama):
    """``num_ctx`` を使い切ったと報告する。**実際の ollama はこれを黙って行う。**"""

    def generate(self, model, prompt, options):
        row = super().generate(model, prompt, options)
        row["prompt_eval_count"] = options["num_ctx"]
        return row


class NearLimitOllama(FakeOllama):
    def generate(self, model, prompt, options):
        row = super().generate(model, prompt, options)
        row["prompt_eval_count"] = options["num_ctx"] - 1
        return row


def test_a_truncated_prompt_stops_the_run(tmp_path: Path):
    """**エラーも警告も出ないので、こちらで見るしかない**（§15.2）。

    実測では 7,821 文字を num_ctx 4096 に投げると prompt_eval_count が
    2,050 で止まり、モデルは「文中に記述はありません」と答えた。
    そのまま採点すると「長文脈で事実を保持できない」という結論が出るが、
    実際には事実を渡していない。
    """
    with pytest.raises(ContextOverflow, match="切り詰められている"):
        _run(tmp_path, OverflowingOllama(), repeats=1)


def test_a_prompt_just_under_the_limit_is_allowed(tmp_path: Path):
    """**境界で止めない。** 使い切っていなければ切り詰めは起きていない。"""
    progress = _run(tmp_path, NearLimitOllama(), repeats=1)
    assert progress.generated == 1


def test_a_failed_generation_does_not_trigger_the_check(tmp_path: Path):
    """生成が失敗した行には ``prompt_eval_count`` が無い。そこで落ちない。"""

    class Broken(FakeOllama):
        def generate(self, model, prompt, options):
            raise OllamaError("届かない")

    progress = _run(tmp_path, Broken(), repeats=1)
    assert progress.failed == 1


def test_prompt_too_long_becomes_context_overflow_without_a_row(tmp_path: Path):
    """サーバが拒否したら生成失敗の行として残して先へ進まず、run を止める。"""

    class Rejecting(FakeOllama):
        def generate(self, model, prompt, options):
            raise PromptTooLong("exceeds the available context size")

    with pytest.raises(ContextOverflow, match="exceeds the available context size"):
        _run(tmp_path, Rejecting(), repeats=1)
    store = RunStore(tmp_path, "r")
    with store:
        assert store.completed_keys()[0] == set()
    assert not any(
        p.read_text().strip() for p in tmp_path.rglob("generations.jsonl") if p.is_file()
    )


def test_run_records_the_target_case_ids_and_overwrites_them(tmp_path: Path):
    """中断した run を `qb report` で検出するための、対象ケースの記録（#12）。"""
    other = parse_case(
        {
            "id": "b",
            "dim": "reason",
            "task": "t",
            "lang": "ja",
            "prompt": "q",
            "score": {"kind": "exact"},
        },
        Path("b.yaml"),
    )
    with RunStore(tmp_path, "r") as store:
        run(
            store=store,
            client=FakeOllama(),
            cases=[other, CASE],
            models=["m"],
            repeats=1,
            report=lambda _m: None,
        )
        assert store.read_meta()["case_ids"] == ["a", "b"]
        run(
            store=store,
            client=FakeOllama(),
            cases=[CASE],
            models=["m"],
            repeats=1,
            report=lambda _m: None,
        )
        assert store.read_meta()["case_ids"] == ["a"]


def test_run_records_the_plan_before_asking_the_server(tmp_path: Path):
    """対象の記録は、モデル情報の取得より**前**に書く（#12）。

    取得の待ちで止まると、後ろで書く形では記録が残らず、`qb report` が中断に気づけない。
    """

    class Interrupted(FakeOllama):
        def model_info(self, model: str):
            raise KeyboardInterrupt

    with RunStore(tmp_path, "r") as store:
        with pytest.raises(KeyboardInterrupt):
            run(
                store=store,
                client=Interrupted(),
                cases=[CASE],
                models=["m", "n"],
                repeats=1,
                report=lambda _m: None,
            )
        meta = store.read_meta()
        assert meta["case_ids"] == ["a"]
        assert sorted(meta["models"]) == ["m", "n"]


# ------------------------- モデル名の表記ゆれ（#27）


class ResolvingOllama(FakeOllama):
    """実機の ``Ollama.model_info`` と同じく、タグを省いた名前を ``:latest`` に解決して返す。

    タグは最後の ``/`` より後ろの ``:``（``registry:5000/model`` のポートはタグではない）。
    """

    def model_info(self, model):
        resolved = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
        return ModelInfo(resolved, self.digest, "1.5B", "Q4", "qwen2", 32768)


def _run_models(tmp_path, client, models, *, notices=None, **kwargs):
    with RunStore(tmp_path, "r") as store:
        return run(
            store=store,
            client=client,
            cases=[CASE],
            models=models,
            repeats=1,
            report=lambda _msg: None,
            notify=(notices.append if notices is not None else lambda _msg: None),
            **kwargs,
        )


def _recorded_models(tmp_path) -> list[str]:
    rows, _ = RunStore(tmp_path, "r").generations()
    return [row["model"] for row in rows]


def test_new_run_records_the_resolved_model_name(tmp_path: Path):
    _run_models(tmp_path, ResolvingOllama(), ["llama3.2"])
    assert _recorded_models(tmp_path) == ["llama3.2:latest"]
    meta = RunStore(tmp_path, "r").read_meta()
    assert set(meta["model_digests"]) == {"llama3.2:latest"}


def test_spellings_of_one_model_in_one_call_are_merged(tmp_path: Path):
    """同じモデルを 2 回測らない。最初に出た位置の順序を保ち、まとめたことを知らせる。"""
    notices: list[str] = []
    client = ResolvingOllama()
    _run_models(tmp_path, client, ["b", "a", "b:latest"], notices=notices)
    assert client.generated == 2
    assert _recorded_models(tmp_path) == ["b:latest", "a:latest"]
    assert len(notices) == 1
    assert "b:latest" in notices[0]


def test_notice_lists_every_typed_name_in_typed_order(tmp_path: Path):
    """注記は記録名ごとに、打った名前を打った順に全部並べる（最初に打った名前も落とさない）。"""
    notices: list[str] = []
    _run_models(tmp_path, ResolvingOllama(), ["b", "a", "b:latest"], notices=notices)
    assert notices == ["注記: 同じモデルを指す名前をまとめた（b, b:latest -> b:latest）"]


def test_notice_shows_a_name_typed_twice(tmp_path: Path):
    notices: list[str] = []
    _run_models(tmp_path, ResolvingOllama(), ["a", "a"], notices=notices)
    assert notices == ["注記: 同じモデルを指す名前をまとめた（a, a -> a:latest）"]


class DriftingOllama(ResolvingOllama):
    """問い合わせのたびに digest が d1, d2, ... と変わる fake。"""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def model_info(self, model):
        self.calls += 1
        return dataclasses.replace(super().model_info(model), digest=f"d{self.calls}")


def test_a_second_name_for_the_same_model_is_ignored_even_if_its_digest_differs(tmp_path: Path):
    """同じ記録名に解決される 2 つ目の問い合わせは無視する。

    ガードが無いと、2 回目の digest（d2）が 1 回目（d1）と比べられて ``DigestDrift`` になる
    （``--allow-digest-drift`` なら d2 で上書きされ、完了キーと meta が変わる）。
    """
    client = DriftingOllama()
    _run_models(tmp_path, client, ["a", "a:latest"])
    assert client.calls >= 2
    assert client.generated == 1
    meta = RunStore(tmp_path, "r").read_meta()
    assert meta["model_digests"] == {"a:latest": "d1"}


def test_no_notice_when_nothing_is_merged(tmp_path: Path):
    notices: list[str] = []
    _run_models(tmp_path, ResolvingOllama(), ["a", "b"], notices=notices)
    assert notices == []


def test_resume_keeps_the_spelling_recorded_by_an_old_run(tmp_path: Path):
    """正規化前の版で ``llama3.2`` として記録した run を ``llama3.2:latest`` で再開しても、
    再生成せず、記録済みの表記を使い続ける（レポートで 2 行にしない）。"""
    _run_models(tmp_path, FakeOllama(), ["llama3.2"])  # 旧版: 打った名前のまま記録する
    client = ResolvingOllama()
    progress = _run_models(tmp_path, client, ["llama3.2:latest"])
    assert (progress.generated, progress.skipped, client.generated) == (0, 1, 0)
    assert _recorded_models(tmp_path) == ["llama3.2"]
    meta = RunStore(tmp_path, "r").read_meta()
    assert set(meta["models"]) == {"llama3.2"}


def test_old_spelling_is_kept_by_spelling_alone_when_no_digest_was_recorded(tmp_path: Path):
    _run_models(tmp_path, FakeOllama(), ["llama3.2"])
    with RunStore(tmp_path, "r") as store:
        meta = store.read_meta()
        store.write_meta({k: v for k, v in meta.items() if k != "model_digests"})
    client = ResolvingOllama()
    progress = _run_models(tmp_path, client, ["llama3.2:latest"])
    assert (progress.generated, client.generated) == (0, 0)
    assert _recorded_models(tmp_path) == ["llama3.2"]


def test_old_spelling_with_another_digest_aborts_by_default(tmp_path: Path):
    """表記だけ違う名前は同じモデル。中身が変わっていれば、その表記で digest の検査に掛ける。

    解決後の名前で新しく測ると、モデルの更新が警告なしにレポートの 2 行目になる。
    """
    _run_models(tmp_path, FakeOllama(digest="d1"), ["llama3.2"])
    with pytest.raises(DigestDrift, match="allow-digest-drift"):
        _run_models(tmp_path, ResolvingOllama(digest="d2"), ["llama3.2:latest"])


def test_old_spelling_with_another_digest_can_be_allowed_explicitly(tmp_path: Path):
    _run_models(tmp_path, FakeOllama(digest="d1"), ["llama3.2"])
    client = ResolvingOllama(digest="d2")
    progress = _run_models(tmp_path, client, ["llama3.2:latest"], allow_digest_drift=True)
    assert (progress.generated, client.generated) == (1, 1)
    assert _recorded_models(tmp_path) == ["llama3.2", "llama3.2"]
    meta = RunStore(tmp_path, "r").read_meta()
    assert set(meta["models"]) == {"llama3.2"}
    assert meta["model_digests"] == {"llama3.2": "d2"}


def test_old_spelling_of_another_model_is_not_reused(tmp_path: Path):
    """digest が同じでも、表記の正規化で一致しない名前は流用しない。"""
    _run_models(tmp_path, FakeOllama(), ["other"])
    client = ResolvingOllama()
    _run_models(tmp_path, client, ["llama3.2"])
    assert client.generated == 1
    assert _recorded_models(tmp_path) == ["other", "llama3.2:latest"]


def test_exact_resolved_name_wins_over_an_old_spelling(tmp_path: Path):
    """両方の表記が記録済みなら（旧版で 2 通りに打った run）、解決後の名前そのものを使う。"""
    _run_models(tmp_path, FakeOllama(), ["llama3.2"])
    with RunStore(tmp_path, "r") as store:
        meta = store.read_meta()
        digests = {**meta["model_digests"], "llama3.2:latest": "d1"}
        store.write_meta({**meta, "model_digests": digests})
    client = ResolvingOllama()
    _run_models(tmp_path, client, ["llama3.2"])
    assert _recorded_models(tmp_path) == ["llama3.2", "llama3.2:latest"]
    meta = RunStore(tmp_path, "r").read_meta()
    assert set(meta["models"]) == {"llama3.2:latest"}


def test_registry_port_is_not_taken_for_a_tag(tmp_path: Path):
    """``registry.example:5000/model`` の ``:5000`` はタグではない。``:latest`` と同じモデル。"""
    _run_models(tmp_path, FakeOllama(), ["registry.example:5000/model"])  # 旧版の記録
    client = ResolvingOllama()
    progress = _run_models(tmp_path, client, ["registry.example:5000/model:latest"])
    assert (progress.generated, client.generated) == (0, 0)
    assert _recorded_models(tmp_path) == ["registry.example:5000/model"]


class _FailsAt(ResolvingOllama):
    """問い合わせの途中で止まる（サーバの失敗・中断）。"""

    def __init__(self, where: str):
        super().__init__()
        self.where = where

    def model_info(self, model):
        if self.where == "model_info":
            raise OllamaError("届かない")
        return super().model_info(model)

    def version(self):
        if self.where == "version":
            raise OllamaError("届かない")
        return super().version()


@pytest.mark.parametrize("where", ["model_info", "version"])
@pytest.mark.parametrize(
    ("first", "recorded", "again"),
    [
        # 正規化済みの run（記録は :latest）をタグなしで再実行する
        (ResolvingOllama, "llama3.2:latest", "llama3.2"),
        # 逆向き: 旧版の記録（タグなし）を :latest で再実行する
        (FakeOllama, "llama3.2", "llama3.2:latest"),
    ],
)
def test_interrupted_rerun_keeps_the_recorded_spelling_in_meta(
    tmp_path: Path, where, first, recorded, again
):
    """問い合わせ前に書く meta でも記録済みの表記を使う。

    打った名前で書くと、中断した時点で ``meta.models`` のキーが外れ、``qb report`` が
    生成済みのモデルを未生成と警告して終了コード 1 になる。前回の諸元も消える。
    """
    from quirkbench.report.aggregate import aggregate

    _run_models(tmp_path, first(), [recorded])
    before = RunStore(tmp_path, "r").read_meta()["models"][recorded]
    with pytest.raises(OllamaError):
        _run_models(tmp_path, _FailsAt(where), [again, recorded])
    store = RunStore(tmp_path, "r")
    meta = store.read_meta()
    assert meta["models"] == {recorded: before}
    assert aggregate(store, [CASE]).unrun_cases == []


class _GenerationFails(ResolvingOllama):
    def generate(self, model, prompt, options):
        raise OllamaError("boom")


@pytest.mark.parametrize("typed", ["llama3.2", "llama3.2:latest"])
def test_resume_after_only_the_plan_was_written_ends_on_the_resolved_name(tmp_path: Path, typed):
    """生成が無く ``meta.models`` だけ残った run の再開は、新しい run と同じ表記で終わる。"""
    from quirkbench.report.aggregate import aggregate

    with pytest.raises(OllamaError):
        _run_models(tmp_path, _FailsAt("model_info"), ["llama3.2"])
    assert set(RunStore(tmp_path, "r").read_meta()["models"]) == {"llama3.2"}
    _run_models(tmp_path, ResolvingOllama(), [typed])
    store = RunStore(tmp_path, "r")
    assert set(store.read_meta()["models"]) == {"llama3.2:latest"}
    assert set(_recorded_models(tmp_path)) == {"llama3.2:latest"}
    assert aggregate(store, [CASE]).unrun_cases == []


@pytest.mark.parametrize("source", ["completed", "model_digests", "models"])
def test_meta_before_asking_reads_each_kind_of_record(tmp_path: Path, source):
    """記録済みの表記は、完了キー・``model_digests``・``meta.models`` のどれか 1 つにあれば使う。"""
    first = ResolvingOllama() if source == "completed" else _GenerationFails()
    _run_models(tmp_path, first, ["llama3.2"])  # 記録は llama3.2:latest
    keep = {"completed": set(), "model_digests": {"model_digests"}, "models": {"models"}}[source]
    with RunStore(tmp_path, "r") as store:
        meta = store.read_meta()
        dropped = {"model_digests", "models"} - keep
        store.write_meta({k: v for k, v in meta.items() if k not in dropped})
    with pytest.raises(OllamaError):
        _run_models(tmp_path, _FailsAt("model_info"), ["llama3.2"])
    assert set(RunStore(tmp_path, "r").read_meta()["models"]) == {"llama3.2:latest"}

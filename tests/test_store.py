"""永続化と resume。壊れた行の扱いが要点。"""

import os
from pathlib import Path

import pytest

from quirkbench import store as store_mod
from quirkbench.store import RunLocked, RunStore, StoreError, read_jsonl


def _row(**overrides):
    base = dict(
        gen_id="g",
        model="m",
        model_digest="d",
        case_id="c",
        prompt_hash="p",
        seed=1,
        options_hash="o",
        attempt=0,
    )
    return {**base, **overrides}


def test_append_and_read_back(tmp_path: Path):
    with RunStore(tmp_path, "r") as store:
        for i in range(3):
            store.append_generation(_row(gen_id=f"g{i}", seed=i))
        rows, report = store.generations()
    assert len(rows) == 3
    assert report.total == 3
    assert not report.has_warning


def test_prompts_are_deduplicated(tmp_path: Path):
    """longctx は同じ長文が何十回も繰り返されるので、素直に書くと桁違いに膨らむ。"""
    with RunStore(tmp_path, "r") as store:
        store.append_prompt("h", "本文")
        store.append_prompt("h", "本文")
        rows, _ = read_jsonl(store.dir / "prompts.jsonl")
    assert len(rows) == 1


def test_corrupt_tail_is_dropped_silently(tmp_path: Path):
    """kill された瞬間の書きかけ。キーが復元できないので単に再実行されればよい。"""
    with RunStore(tmp_path, "r") as store:
        store.append_generation(_row())
        path = store.dir / "generations.jsonl"
        path.write_text(path.read_text() + '{"gen_id": "part')
        rows, report = store.generations()
    assert len(rows) == 1
    assert report.corrupt_tail
    assert not report.has_warning


def test_corrupt_middle_is_reported(tmp_path: Path):
    """途中の破損はディスク障害か二重起動の兆候。末尾と同じ扱いにしてはいけない。"""
    with RunStore(tmp_path, "r") as store:
        store.append_generation(_row(gen_id="a"))
        store.append_generation(_row(gen_id="b"))
        path = store.dir / "generations.jsonl"
        lines = path.read_text().split("\n")
        lines[0] = "{broken"
        path.write_text("\n".join(lines))
        rows, report = store.generations()
    assert report.corrupt_middle == 1
    assert report.has_warning
    assert len(rows) == 1


def test_completed_keys_exclude_failed_rows(tmp_path: Path):
    """失敗した生成を完了扱いにすると、永久に再試行されなくなる。"""
    with RunStore(tmp_path, "r") as store:
        store.append_generation(_row(gen_id="ok", seed=1))
        store.append_generation(_row(gen_id="ng", seed=2, error="boom"))
        completed, _ = store.completed_keys()
    assert ("m", "d", "c", "p", 1, "o", 0) in completed
    assert ("m", "d", "c", "p", 2, "o", 0) not in completed


def test_second_process_cannot_acquire_lock(tmp_path: Path):
    store = RunStore(tmp_path, "r")
    store.__enter__()
    try:
        with pytest.raises(RunLocked):
            RunStore(tmp_path, "r").__enter__()
    finally:
        store.__exit__()


def test_lock_is_released_on_exit(tmp_path: Path):
    with RunStore(tmp_path, "r"):
        pass
    with RunStore(tmp_path, "r"):
        pass  # 例外が出なければよい


def test_meta_roundtrip(tmp_path: Path):
    with RunStore(tmp_path, "r") as store:
        store.write_meta({"run_id": "r", "model_digests": {"m": "d"}})
        assert store.read_meta()["model_digests"]["m"] == "d"


def test_unreliable_fs_is_flagged(tmp_path: Path):
    """flock はネットワーク/同期 FS で信頼できないので、黙って走らせない。"""
    icloud = Path.home() / "Library" / "Mobile Documents" / "runs"
    assert RunStore(icloud, "r").warn_unreliable_fs() is not None
    assert RunStore(tmp_path, "r").warn_unreliable_fs() is None


def test_completed_keys_uses_the_shared_derivation(tmp_path):
    """完了キーを手で組み直さない。

    keys.completion_key に要素が 1 つ増えたとき、手書きのタプルは静かに一致
    しなくなり、resume が全件ミスして数時間ぶんを再生成する。キー自体は
    自己整合しているのでテストも通ってしまう（Opus の指摘）。
    """
    from quirkbench import keys

    row = {
        "model": "m",
        "model_digest": "d",
        "case_id": "c",
        "prompt_hash": "p",
        "seed": 7,
        "options_hash": "o",
        "attempt": 0,
    }
    with RunStore(tmp_path, "r") as store:
        store.append_generation({"gen_id": "g", **row})
        found, _ = store.completed_keys()
    assert found == {keys.completion_key(row)}


def test_rows_missing_key_fields_are_counted_not_silently_skipped(tmp_path):
    """完了キーの項目が欠けた行を、None 入りのキーにしない。

    None 入りのキーは何とも一致しないので**黙って再生成されるだけ**になり、
    壊れた行が何度でも湧いていることに気づけない。中間の破損行と同じ扱いで数える。
    """
    with RunStore(tmp_path, "r") as store:
        store.append_generation({"gen_id": "g1", "model": "m", "case_id": "c"})  # 大半が欠落
        store.append_generation(
            {
                "gen_id": "g2",
                "model": "m",
                "model_digest": "d",
                "case_id": "c",
                "prompt_hash": "p",
                "seed": 1,
                "options_hash": "o",
                "attempt": 0,
            }
        )
        found, report = store.completed_keys()
    assert len(found) == 1
    assert report.missing_fields == 1
    assert report.has_warning


# ------------------------------------------------- 書きかけの行への追記 (#12)


def test_append_after_a_partial_line_closes_it_first(tmp_path: Path):
    """書きかけの末尾に続けて書くと、新しい行が書きかけの行に飲まれて失われる。"""
    with RunStore(tmp_path, "r") as store:
        store.append_generation({"a": 1})
        path = store.dir / "generations.jsonl"
        with open(path, "a", encoding="utf-8") as handle:
            handle.write('{"a": 2, "resp')
        store.append_generation({"a": 3})
        rows, report = store.generations()
    assert rows == [{"a": 1}, {"a": 3}]
    assert report.corrupt_middle == 1
    assert not report.corrupt_tail


def test_append_does_not_add_a_blank_line_after_a_clean_line(tmp_path: Path):
    with RunStore(tmp_path, "r") as store:
        store.append_generation({"a": 1})
        store.append_generation({"a": 2})
        text = (store.dir / "generations.jsonl").read_text(encoding="utf-8")
    assert text.count("\n") == 2
    assert "\n\n" not in text


def test_append_to_an_empty_file_adds_no_leading_newline(tmp_path: Path):
    with RunStore(tmp_path, "r") as store:
        (store.dir / "generations.jsonl").write_text("", encoding="utf-8")
        store.append_generation({"a": 1})
        text = (store.dir / "generations.jsonl").read_text(encoding="utf-8")
    assert text.startswith("{")


# ------------------------------------------------------- 辞書でない行 (#12)


@pytest.mark.parametrize("bad", ["123", "[1]", '"x"', "null"])
def test_a_non_dict_row_is_a_corrupt_middle_line(tmp_path: Path, bad: str):
    path = tmp_path / "x.jsonl"
    path.write_text(f'{{"a": 1}}\n{bad}\n{{"a": 2}}\n', encoding="utf-8")
    rows, report = read_jsonl(path)
    assert rows == [{"a": 1}, {"a": 2}]
    assert report.corrupt_middle == 1
    assert not report.corrupt_tail


@pytest.mark.parametrize("bad", ["123", "[1]", '"x"', "null"])
def test_a_non_dict_row_at_the_end_is_a_corrupt_tail(tmp_path: Path, bad: str):
    path = tmp_path / "x.jsonl"
    path.write_text(f'{{"a": 1}}\n{bad}\n', encoding="utf-8")
    rows, report = read_jsonl(path)
    assert rows == [{"a": 1}]
    assert report.corrupt_tail
    assert report.corrupt_middle == 0


# ------------------------------------------------------------ meta (#12)


def test_write_meta_replaces_atomically_and_syncs(tmp_path: Path, monkeypatch):
    synced: list[int] = []
    real = os.fsync
    monkeypatch.setattr(store_mod.os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    with RunStore(tmp_path, "r") as store:
        store.write_meta({"a": 1})
        assert store.read_meta() == {"a": 1}
        assert synced
        assert [p.name for p in store.dir.iterdir() if p.name != ".lock"] == ["meta.json"]


def test_write_meta_goes_through_os_replace(tmp_path: Path, monkeypatch):
    calls: list[tuple[str, str]] = []
    real = os.replace
    monkeypatch.setattr(
        store_mod.os, "replace", lambda a, b: (calls.append((str(a), str(b))), real(a, b))[1]
    )
    with RunStore(tmp_path, "r") as store:
        store.write_meta({"a": 1})
    assert len(calls) == 1
    assert calls[0][1].endswith("meta.json")
    assert Path(calls[0][0]).parent == Path(calls[0][1]).parent


def test_write_meta_fsyncs_the_parent_directory_after_the_replace(tmp_path: Path, monkeypatch):
    events: list[tuple[str, object]] = []
    real_fsync, real_replace, real_open = os.fsync, os.replace, os.open
    dir_fds: list[int] = []

    def fake_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if Path(path) == tmp_path / "r" and flags == os.O_RDONLY:
            dir_fds.append(fd)
        return fd

    def fake_fsync(fd):
        events.append(("fsync-dir" if fd in dir_fds else "fsync", fd))
        real_fsync(fd)

    def fake_replace(a, b):
        events.append(("replace", str(b)))
        real_replace(a, b)

    with RunStore(tmp_path, "r") as store:
        monkeypatch.setattr(store_mod.os, "open", fake_open)
        monkeypatch.setattr(store_mod.os, "fsync", fake_fsync)
        monkeypatch.setattr(store_mod.os, "replace", fake_replace)
        store.write_meta({"a": 1})
        monkeypatch.undo()
    kinds = [kind for kind, _ in events]
    assert kinds == ["fsync", "replace", "fsync-dir"]
    assert len(dir_fds) == 1


@pytest.mark.parametrize("target", ["fsync", "replace"])
def test_write_meta_failure_keeps_the_original_and_removes_the_temp_file(
    tmp_path: Path, monkeypatch, target: str
):
    with RunStore(tmp_path, "r") as store:
        store.write_meta({"a": 1})

        def boom(*_a, **_k):
            raise OSError("disk full")

        monkeypatch.setattr(store_mod.os, target, boom)
        with pytest.raises(OSError):
            store.write_meta({"a": 2})
        monkeypatch.undo()
        assert store.read_meta() == {"a": 1}
        assert [p.name for p in store.dir.iterdir() if p.name != ".lock"] == ["meta.json"]


def test_write_meta_directory_fsync_failure_propagates_and_keeps_the_new_meta(
    tmp_path: Path, monkeypatch
):
    """置き換えは済んでいる。失敗は伝えるが、新しい meta は消さず、fd も閉じる。"""
    real_fsync, real_close = os.fsync, os.close
    calls: list[int] = []
    closed: list[int] = []

    def fake_fsync(fd):
        calls.append(fd)
        if len(calls) == 2:  # 1 回目は一時ファイル、2 回目が親ディレクトリ
            raise OSError("fsync on directory not supported")
        real_fsync(fd)

    def fake_close(fd):
        closed.append(fd)
        real_close(fd)

    with RunStore(tmp_path, "r") as store:
        store.write_meta({"a": 1})
        monkeypatch.setattr(store_mod.os, "fsync", fake_fsync)
        monkeypatch.setattr(store_mod.os, "close", fake_close)
        with pytest.raises(OSError):
            store.write_meta({"a": 2})
        monkeypatch.undo()
        assert len(calls) == 2
        assert calls[1] in closed
        assert store.read_meta() == {"a": 2}
        assert [p.name for p in store.dir.iterdir() if p.name != ".lock"] == ["meta.json"]


@pytest.mark.parametrize("text", ['{"run_id": "r", "mod', "[1]", "123", "null"])
def test_a_corrupt_meta_is_a_store_error_naming_the_file(tmp_path: Path, text: str):
    with RunStore(tmp_path, "r") as store:
        (store.dir / "meta.json").write_text(text, encoding="utf-8")
        with pytest.raises(StoreError) as exc:
            store.read_meta()
    assert str(store.dir / "meta.json") in str(exc.value)

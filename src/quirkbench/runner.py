"""生成の実行（オーケストレーションのみ）。

HTTP は :mod:`ollama`、永続化は :mod:`store`、キーの導出は :mod:`keys` が持つ。
ここに処理を集めない。

**モデル単位でまとめて回す。** ケースごとにモデルを切り替えるとその都度モデルのロードが走り、
実時間が数倍になるうえ ``load_duration`` の測定も汚れる。
"""

from __future__ import annotations

import platform
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from . import keys
from .cases import Case
from .clock import now_iso
from .ollama import ModelInfo, Ollama, OllamaError, PromptTooLong, has_tag
from .store import RunStore


class DigestDrift(RuntimeError):
    """run の途中でモデルの中身が入れ替わった。"""


class ContextOverflow(RuntimeError):
    """プロンプトが ``num_ctx`` に収まらない（§15.2）。生成失敗の行として記録して先へ進まない。

    既定の ollama はエラーも警告も出さず**黙って切り詰める**。実測では 7,821 文字を
    ``num_ctx`` 4096 に投げると ``prompt_eval_count`` が 2,050 で止まり、モデルは
    「文中に記述はありません」と答えた。そのまま採点すると
    「長文脈で事実を保持できない」という結論が出るが、
    **実際には事実を渡していない。**

    主な検出は、``Ollama.generate`` が ``truncate: false`` を付け、サーバが
    ``PromptTooLong`` で拒否すること。`qb lint-cases` の静的見積り（§15.2）は
    トークナイザの近似なので、実測側でも止める。
    """


@dataclass
class Progress:
    total: int = 0
    skipped: int = 0
    generated: int = 0
    failed: int = 0


def host_info() -> dict[str, Any]:
    def sysctl(name: str) -> str:
        try:
            return subprocess.run(
                ["sysctl", "-n", name], capture_output=True, text=True, timeout=5
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    memsize = sysctl("hw.memsize")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": sysctl("machdep.cpu.brand_string"),
        "ram_gb": round(int(memsize) / 1024**3) if memsize.isdigit() else None,
        "python": platform.python_version(),
    }


def plan_work(
    cases: Iterable[Case], models: Iterable[str], repeats: int, base_seed: int
) -> list[tuple[str, Case, int]]:
    """(model, case, seed) の並び。モデル単位でまとまる順序で返す。

    ケースごとにモデルを切り替えると毎回ロードが走り、``load_duration`` も汚れる
    （実測: 1209ms → 135ms → 97ms）。反復の連番は seed の導出にしか使わないので返さない。
    """
    return [
        (model, case, base_seed + index)
        for model in models
        for case in cases
        for index in range(repeats)
    ]


def _with_tag(name: str) -> str:
    """タグを省いた名前を ``:latest`` 付きにそろえる（ollama 自身の規約）。"""
    return name if has_tag(name) else f"{name}:latest"


def split_spellings(models: list[str]) -> list[list[str]]:
    """同じモデルを指す名前（``_with_tag`` で一致するもの）が 2 つ以上ある組を返す。

    #27 より前の版は打った名前のまま記録したので、``a`` と ``a:latest`` が
    両方記録された run は、集計で別のモデルとして 2 行になる。
    """
    groups: dict[str, list[str]] = {}
    for name in models:
        groups.setdefault(_with_tag(name), []).append(name)
    return [names for names in groups.values() if len(set(names)) > 1]


def _recorded_name(name: str, recorded: set[str]) -> str:
    """この run で使うモデルの表記。**名前だけで決める**（サーバに聞かない）。

    #27 より前の版は打った名前のまま記録していた。``name`` がまだ記録に無く、
    表記の正規化（タグなし ⇔ ``:latest``）で一致する記録済みの名前があれば、
    **記録済みの表記を使い続ける。** 使わないと完了キーが別物になって再生成され、
    レポートに同じモデルが 2 行並ぶ。digest は見ない — 中身が変わっていれば、
    その表記のまま呼び出し側の digest の検査（``DigestDrift``）に掛かる。
    """
    if name in recorded:
        return name
    for candidate in sorted(recorded):
        if _with_tag(candidate) == _with_tag(name):
            return candidate
    return name


def _stderr(message: str) -> None:
    print(message, file=sys.stderr)


def run(
    *,
    store: RunStore,
    client: Ollama,
    cases: list[Case],
    models: list[str],
    repeats: int,
    base_seed: int = 1000,
    allow_digest_drift: bool = False,
    report: Callable[[str], None] = print,
    notify: Callable[[str], None] = _stderr,
) -> Progress:
    completed, read_report = store.completed_keys()
    if read_report.has_warning:
        report(
            f"警告: generations.jsonl の途中に壊れた行が {read_report.corrupt_middle} 件ある。"
            "ディスク障害か二重起動の可能性がある"
        )
    if read_report.corrupt_tail:
        report("注記: 末尾に書きかけの行があったので捨てた（該当の生成は再実行される）")

    unreliable = store.warn_unreliable_fs()
    if unreliable:
        report(f"警告: {unreliable}")

    previous_meta = store.read_meta()
    # **対象の記録は、サーバに問い合わせる前に書く。** モデル情報の取得の待ちで止まると、
    # 後ろで書く形では記録が残らず、`qb report` が中断に気づけない。モデルの諸元は
    # 分かっている分（前回の記録）だけを入れ、揃ってから下で上書きする
    # **ここでも記録済みの表記を使う**（サーバに聞かずに判別できる範囲で）。打った名前で
    # 書くと、中断した時点で `meta.models` のキーが記録と外れ、`qb report` が生成済みの
    # モデルを未生成と警告する。前回の諸元も引けなくなる（#27）
    completed_models = {key[0] for key in completed}
    known_models = previous_meta.get("models") or {}
    planned = completed_models | set(previous_meta.get("model_digests") or {}) | set(known_models)
    meta = {
        **previous_meta,
        "run_id": store.run_id,
        "created_at": previous_meta.get("created_at") or now_iso(),
        "models": {
            label: known_models.get(label, {})
            for label in (_recorded_name(m, planned) for m in models)
        },
        # 中断した run を `qb report` で見つけるための、対象ケースの記録。毎回上書き
        "case_ids": sorted({case.id for case in cases}),
    }
    store.write_meta(meta)
    known_digests: dict[str, str] = dict(meta.get("model_digests") or {})

    # **解決後の名前で表記を決めるのはここ 1 箇所**（規則は上と同じ `_recorded_name`）。
    # 以降（生成の記録・完了キー・meta）は打った名前ではなく、ここで決めた表記を使う（#27）
    infos: dict[str, ModelInfo] = {}
    typed_names: dict[str, list[str]] = {}
    for typed in models:
        info = client.model_info(typed)
        model = _recorded_name(info.name, set(known_digests) | completed_models)
        typed_names.setdefault(model, []).append(typed)
        if model in infos:
            continue
        previous = known_digests.get(model)
        if previous and previous != info.digest:
            message = (
                f"{model} の digest が run の途中で変わった "
                f"({previous[:12]} -> {info.digest[:12]})。"
            )
            if not allow_digest_drift:
                raise DigestDrift(message + " --allow-digest-drift で続行できる")
            report("警告: " + message + " 続行する（レポートは両方の digest を併記する）")
        infos[model] = info
        known_digests[model] = info.digest
    # 記録名ごとに、打った名前を打った順に全部並べる（2 つ以上あるものだけ）
    merged = [
        f"{', '.join(names)} -> {model}" for model, names in typed_names.items() if len(names) > 1
    ]
    if merged:
        notify(f"注記: 同じモデルを指す名前をまとめた（{', '.join(merged)}）")

    ollama_version = client.version()
    store.write_meta(
        {
            **meta,
            "updated_at": now_iso(),
            "ollama_version": ollama_version,
            "host": host_info(),
            "model_digests": known_digests,
            "models": {m: vars(i) for m, i in infos.items()},
            "repeats": repeats,
            "base_seed": base_seed,
        }
    )

    work = plan_work(cases, list(infos), repeats, base_seed)
    progress = Progress(total=len(work))

    for position, (model, case, seed) in enumerate(work, start=1):
        info = infos[model]
        key_parts: keys.KeyParts = {
            "model": model,
            "model_digest": info.digest,
            "case_id": case.id,
            "prompt_hash": case.prompt_hash,
            "seed": seed,
            "options_hash": case.options_hash,
            "attempt": 0,
        }
        if keys.completion_key(key_parts) in completed:
            progress.skipped += 1
            continue

        options = {**case.options, "seed": seed}
        started = time.monotonic()
        try:
            response = client.generate(model, case.prompt, options)
            error = None
        except PromptTooLong as exc:
            # 失敗の行として残して先へ進むと、ケースの num_ctx 不足が失敗率に埋もれる
            raise ContextOverflow(
                f"{case.id} / {model}: プロンプトが num_ctx={options['num_ctx']} に収まらず、"
                f"サーバが拒否した（{exc}）。ケースの num_ctx を上げること"
            ) from exc
        except OllamaError as exc:
            response, error = {}, str(exc)
            progress.failed += 1

        # 古いサーバ（``truncate`` を解さない）への最後の網。**この検査は切り詰めの大半を
        # 捕まえない** — Ollama は切り詰めると ``num_ctx`` より十分小さい値を返す
        # （0.40.19 実測: 約 8,060 字の日本語を ``num_ctx`` 4096 に投げて 2050。
        # ``num_ctx`` 16384 なら収まって 6789 / 6785）。``>=`` が発火するのは
        # ちょうど使い切ったときだけなので、主な防御は ``truncate: false`` の拒否（上）。
        # 記録する前に見る — 記録してから気づいても、その run のデータはもう解釈できない（§15.2）
        used = response.get("prompt_eval_count")
        if error is None and used is not None and int(used) >= int(options["num_ctx"]):
            raise ContextOverflow(
                f"{case.id} / {model}: プロンプトが num_ctx={options['num_ctx']} を使い切っている"
                f"（prompt_eval_count={used}）。**黙って切り詰められている**ので、"
                "測っているのは長文脈保持ではなく切り詰め。ケースの num_ctx を上げること"
            )

        store.append_prompt(case.prompt_hash, case.prompt)
        store.append_generation(
            {
                "gen_id": keys.gen_id(run_id=store.run_id, parts=key_parts),
                "run_id": store.run_id,
                "ts": now_iso(),
                "model": model,
                "model_digest": info.digest,
                "parameter_size": info.parameter_size,
                "quantization_level": info.quantization_level,
                "ollama_version": ollama_version,
                "dimension": case.dim,
                "lang": case.lang,
                "case_id": case.id,
                "prompt_hash": case.prompt_hash,
                "options": options,
                "options_hash": case.options_hash,
                "num_ctx": options["num_ctx"],
                "max_context": info.max_context,
                "seed": seed,
                "attempt": 0,
                "response": response.get("response"),
                "done_reason": response.get("done_reason"),
                "load_duration_ns": response.get("load_duration"),
                "prompt_eval_count": response.get("prompt_eval_count"),
                "prompt_eval_duration_ns": response.get("prompt_eval_duration"),
                "eval_count": response.get("eval_count"),
                "eval_duration_ns": response.get("eval_duration"),
                "total_duration_ns": response.get("total_duration"),
                "wall_seconds": round(time.monotonic() - started, 3),
                "error": error,
            }
        )
        if error is None:
            progress.generated += 1
            completed.add(keys.completion_key(key_parts))

        marker = "ERR" if error else (response.get("done_reason") or "?")
        report(
            f"[{position}/{progress.total}] {model} {case.id} seed={seed} "
            f"{time.monotonic() - started:.1f}s {marker}"
        )

    return progress

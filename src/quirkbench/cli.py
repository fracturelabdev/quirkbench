"""コマンドラインの入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .cases import CaseError, load_cases
from .embed import DEFAULT_EMBED_MODEL, OllamaEmbedder
from .embedcache import CachedEmbedder
from .gate import (
    SandboxUnavailable,
    profile_sha256,
    select_executor,
    verify_positive_controls,
)
from .keys import runner_fingerprint
from .lint import lint
from .ollama import DEFAULT_HOST, Ollama, OllamaError
from .report import (
    render_compare,
    render_gateaudit,
    render_profile,
    render_stability,
)
from .report.aggregate import InconsistentRun, UnrunCase, aggregate
from .report.gateaudit import gate_audit
from .report.stability import stability
from .runner import ContextOverflow, DigestDrift, run, split_spellings
from .sandbox import package_sha256
from .scoring import score_run
from .store import CorruptMeta, RunLocked, RunStore


def _split(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {part.strip() for part in value.split(",") if part.strip()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qb", description="ローカル LLM の癖を測る")
    parser.add_argument("--version", action="version", version=f"quirkbench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser(
        "run",
        help="生成を実行する（同じ --run 名で再実行すると続きから再開する）",
    )
    run_cmd.add_argument("--models", required=True, help="カンマ区切りのモデル名")
    run_cmd.add_argument("--run", default="main", help="run 名。同名なら resume する（既定: main）")
    run_cmd.add_argument("--cases", type=Path, default=Path("cases"), help="ケースのルート")
    run_cmd.add_argument("--runs", type=Path, default=Path("runs"), help="出力のルート")
    run_cmd.add_argument("--repeats", type=int, default=5, help="1 ケースあたりの反復数")
    run_cmd.add_argument("--base-seed", type=int, default=1000)
    run_cmd.add_argument("--dims", help="次元での絞り込み（カンマ区切り）")
    run_cmd.add_argument("--ids", help="ケース ID での絞り込み（カンマ区切り）")
    run_cmd.add_argument("--host", default=DEFAULT_HOST)
    run_cmd.add_argument(
        "--allow-digest-drift",
        action="store_true",
        help="run の途中でモデルの中身が変わっても続行する",
    )

    score_cmd = sub.add_parser(
        "score",
        help="生成済みの応答を採点する（追記のみ。生成は書き換えない）",
    )
    score_cmd.add_argument("--run", default="main")
    score_cmd.add_argument("--cases", type=Path, default=Path("cases"))
    score_cmd.add_argument("--runs", type=Path, default=Path("runs"))
    score_cmd.add_argument("--dims", help="次元での絞り込み（カンマ区切り）")
    score_cmd.add_argument("--ids", help="ケース ID での絞り込み（カンマ区切り）")
    score_cmd.add_argument("--host", default=DEFAULT_HOST, help="埋め込みに使う ollama")
    score_cmd.add_argument(
        "--embed-model",
        default=DEFAULT_EMBED_MODEL,
        help=f"代理指標に使う埋め込みモデル（既定: {DEFAULT_EMBED_MODEL}）",
    )
    score_cmd.add_argument(
        "--unsafe-no-sandbox",
        action="store_true",
        help="隔離なしで生成コードを実行する（darwin 限定・結果は別ファイルに書く）",
    )

    lint_cmd = sub.add_parser(
        "lint-cases",
        help="ケース定義のゲート。1 件でも落ちたら停止する",
    )
    lint_cmd.add_argument("--cases", type=Path, default=Path("cases"))

    report_cmd = sub.add_parser(
        "report",
        help="プロファイル表と比較ビューを出す（1 つの run だけを読む）",
    )
    report_cmd.add_argument("--run", default="main")
    report_cmd.add_argument("--cases", type=Path, default=Path("cases"))
    report_cmd.add_argument("--runs", type=Path, default=Path("runs"))
    report_cmd.add_argument("--out", type=Path, default=Path("reports"))
    report_cmd.add_argument(
        "--all-seeds",
        action="store_true",
        help="比較ビューに全 seed を出す（既定は最小 seed の 1 本）",
    )

    stab = sub.add_parser(
        "stability",
        help="ケースを 1 件抜いた再集計で、z がどこまで動くかを出す（新しい生成はしない）",
    )
    stab.add_argument("--run", default="main")
    stab.add_argument("--cases", type=Path, default=Path("cases"))
    stab.add_argument("--runs", type=Path, default=Path("runs"))
    stab.add_argument("--out", type=Path, default=Path("reports"))

    audit = sub.add_parser(
        "gate-audit",
        help="脱線ゲートが効いているかを、別お題の案を対照にして測る（新しい生成はしない）",
    )
    audit.add_argument("--run", default="main")
    audit.add_argument("--cases", type=Path, default=Path("cases"))
    audit.add_argument("--runs", type=Path, default=Path("runs"))
    audit.add_argument("--out", type=Path, default=Path("reports"))
    audit.add_argument("--host", default=DEFAULT_HOST)
    audit.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)

    status = sub.add_parser("status", help="run の進捗を表示する")
    status.add_argument("--run", default="main")
    status.add_argument("--runs", type=Path, default=Path("runs"))
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    cases = load_cases(args.cases, dims=_split(args.dims), ids=_split(args.ids))
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    client = Ollama(args.host)

    with RunStore(args.runs, args.run) as store:
        progress = run(
            store=store,
            client=client,
            cases=cases,
            models=models,
            repeats=args.repeats,
            base_seed=args.base_seed,
            allow_digest_drift=args.allow_digest_drift,
        )
    print(
        f"\n合計 {progress.total} / 生成 {progress.generated} / "
        f"再開でスキップ {progress.skipped} / 失敗 {progress.failed}"
    )
    return 1 if progress.failed else 0


def _cmd_score(args: argparse.Namespace) -> int:
    cases = load_cases(args.cases, dims=_split(args.dims), ids=_split(args.ids))
    store = RunStore(args.runs, args.run)
    if not store.dir.exists():
        print(f"run {args.run!r} は存在しない", file=sys.stderr)
        return 2
    # **ケースのゲートを先に通す。** 粒度が崩れたケースで採点すると、
    # 数字が出たあとで気づくことになる（§12.2）。
    issues = lint(cases)
    if issues:
        print("ケース定義が規約を満たしていない:", file=sys.stderr)
        for issue in issues:
            print(f"  {issue.case_id}: [{issue.check}] {issue.message}", file=sys.stderr)
        return 2

    executor = None
    fingerprint = ""
    canary_verdict = "not_run"
    if any(case.score.get("kind") == "pytest" for case in cases):
        # **ゲートは実行器を選ぶ層に置く**（§12.10）。採点器側に置くとテスト用の
        # 迂回が要り、その迂回が禁じたスイッチそのものになる。
        try:
            executor = select_executor(unsafe_no_sandbox=args.unsafe_no_sandbox)
        except SandboxUnavailable as exc:
            print(f"実行採点を拒否した: {exc}", file=sys.stderr)
            return 2
        canary_verdict = "skipped(unsafe)" if args.unsafe_no_sandbox else "pass"
        # 陽性対照。**キャッシュを通さない生の実行器で回す**（§12.8）。
        broken = verify_positive_controls(executor, cases)
        if broken:
            print("陽性対照が落ちた。採点を拒否する:", file=sys.stderr)
            for case_id, detail in broken:
                print(f"  {case_id}: {detail}", file=sys.stderr)
            return 2
        fingerprint = runner_fingerprint(
            sandbox_pkg_sha256=package_sha256(),
            profile_sb_sha256=profile_sha256(),
            sandbox_applied=executor.sandbox_applied,
        )

    # 代理指標の採点には ollama が要る。**既定でローカル計算に落とさない**（§13.6）ので、
    # ideate ケースがあるときだけ構築し、届かなければ OllamaError で採点ごと止まる。
    embedder = None
    if any(case.score.get("kind") == "ideate" for case in cases):
        embedder = OllamaEmbedder(Ollama(args.host), args.embed_model)

    with store:
        summary = score_run(
            store, cases, executor=executor, embedder=embedder, fingerprint=fingerprint
        )
        # meta は 1 回だけ読んで 1 回だけ書く。2 回に分けると、後の書き込みが
        # 先の書き込みを読まないまま上書きする形になる
        meta = store.read_meta()
        # **1 件も採点しなかった回は、記録済みの条件を今回の値で上書きしない。**
        # 今回の条件で測った数字が無いのに、記録だけが今回の条件になるため。
        # 実行器の項目と埋め込みの項目は、それぞれ 1 組で意味を持つ。組のどれか 1 つでも
        # 記録済みなら、その組は丸ごと書かない（欠けた項目だけ補うと新旧の値が混ざる）。
        # 組がまだ丸ごと無いときは書く（初回で対象が 0 件でも従来どおり）
        groups: list[dict[str, object]] = []
        skipped_by_group: list[int] = []
        if executor is not None:
            groups.append(
                {
                    "canary_verdict": canary_verdict,
                    "sandbox_applied": executor.sandbox_applied,
                    "runner_fingerprint": fingerprint,
                }
            )
            skipped_by_group.append(summary.skipped_exec)
        if embedder is not None:
            groups.append(
                {
                    "embed_model": embedder.model,
                    "embed_model_digest": embedder.model_digest,
                    "embedder_fingerprint": embedder.fingerprint,
                }
            )
            skipped_by_group.append(summary.skipped_embed)
        # 採点済みでスキップした分は前の条件で採点されたまま（スキップの判定は条件を見ない）。
        # 今回採点した分と条件が違うと、meta は今回の条件になり、混ざったことに気づけない
        if summary.scored > 0:
            _warn_condition_drift(list(zip(groups, skipped_by_group, strict=True)), meta)
        if summary.scored == 0:
            groups = [g for g in groups if not any(k in meta for k in g)]
        fresh = {k: v for g in groups for k, v in g.items()}
        if fresh:
            store.write_meta({**meta, **fresh})
    print(
        f"生成 {summary.total} / 採点 {summary.scored} / "
        f"採点済みスキップ {summary.skipped} / 生成失敗 {summary.generation_errors}"
    )
    if executor is not None:
        print(
            f"サンドボックス起動 {summary.exec_runs} 回 / キャッシュヒット {summary.exec_hits} 回"
        )
    if embedder is not None:
        print(f"埋め込み計算 {summary.embed_runs} 本 / キャッシュヒット {summary.embed_hits} 本")
    # 黙って落とした件数は必ず出す。0 件と「対象外だった」は違う
    for kind, count in sorted(summary.unsupported.items()):
        print(f"  未実装の score.kind {kind!r}: {count} 件を採点していない")
    for case_id, count in sorted(summary.missing_cases.items()):
        print(f"  ケース定義が見つからない {case_id!r}: {count} 件を採点していない")
    if summary.infra:
        print(
            f"  基盤失敗で採点していない: {summary.infra} 件。"
            "原因を取り除いて qb score を回し直すと再採点される"
        )
        for reason, count in sorted(summary.infra_details.items()):
            print(f"    {reason or '理由なし'}: {count} 件")
    # 部分的な結果を成功として返さない。
    # - 基盤失敗と未実装 kind は、採点されていない行が残っている
    # - `generation_errors` は入れない。`qb run` が既に 1 を返すうえ、再開で成功した生成の
    #   過去の失敗行も数えるので、入れると一度失敗した run が永久に 1 になる
    # - `missing_cases` も入れない（上で件数は出す）。ケースを消した・改名した run では
    #   その行は追記専用の jsonl から消えず、採点をやり直しても永久に 1 になる。
    #   `--dims` / `--ids` で絞ったときは対象外の生成が必ずここに入る。
    #   `qb report` が定義に無い生成（`undefined`）を警告に留めるのと揃える
    incomplete = bool(summary.infra or summary.unsupported)
    return 1 if incomplete else 0


def _warn_condition_drift(
    groups: list[tuple[dict[str, object], int]], meta: dict[str, object]
) -> None:
    """記録済みの採点条件が今回の値と違う項目を stderr に出す。終了コードには入れない。

    組（実行器・埋め込み）ごとに、**その組を使う採点済みスキップ**が 1 件以上あるときだけ見る。
    使わない採点（exact など）のスキップだけなら、その組の条件は結果に関係しない。
    """
    for group, skipped in groups:
        changed = [
            f"{key}（記録 {meta[key]!r} / 今回 {value!r}）"
            for key, value in group.items()
            if key in meta and meta[key] != value
        ]
        if skipped > 0 and changed:
            print(
                f"警告: 採点条件が記録と違う: {', '.join(changed)}。"
                f"採点済みでスキップした {skipped} 件は前の条件で採点されている。"
                "条件を揃えるには採点し直すこと",
                file=sys.stderr,
            )


def _warn_unrun(unrun_cases: list[UnrunCase]) -> bool:
    """記録された対象のケースが未生成のものを stderr に出す。あれば True（終了コード 1 の理由）。"""
    for unrun in unrun_cases:
        print(
            f"  警告: 記録された対象のケース {unrun.case_id} が、モデル "
            f"{', '.join(unrun.models)} で 1 件も生成されていない。qb run を回し直すこと",
            file=sys.stderr,
        )
    return bool(unrun_cases)


def _warn_split_spellings(models: list[str]) -> None:
    """同じモデルが 2 つの表記で記録されていれば stderr に出す。集計と終了コードは変えない。"""
    for names in split_spellings(models):
        print(
            f"  警告: 同じモデルが {len(names)} つの表記で記録されている（{', '.join(names)}）。"
            "別の行として集計している",
            file=sys.stderr,
        )


def _cmd_report(args: argparse.Namespace) -> int:
    """**1 つの run だけを読む**（§14.1）。複数 run の結合はしない。

    残差はケース内でモデル間の平均を引くので、run をまたぐと
    **引き算の相手が別の測定条件で測られたもの**になる。
    """
    cases = load_cases(args.cases)
    store = RunStore(args.runs, args.run)
    if not store.dir.exists():
        print(f"run {args.run!r} は存在しない", file=sys.stderr)
        return 2

    agg = aggregate(store, cases)
    out_dir = args.out / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(render_profile.render(agg), encoding="utf-8")
    seed = render_compare.pick_seed(store, cases)
    (out_dir / "compare.md").write_text(
        render_compare.render(store, cases, seed=seed, all_seeds=args.all_seeds),
        encoding="utf-8",
    )

    print(f"{out_dir / 'report.md'}")
    print(f"{out_dir / 'compare.md'}")
    excluded = [c for c in agg.cases if not c.discriminating]
    print(
        f"モデル {len(agg.models)} / ケース {len(agg.cases)}"
        f"（識別力なし {len(excluded)}）/ 生成 {agg.total_generations}"
    )
    # 黙って落とした件数は必ず出す（§14.2）
    if agg.unscored:
        print(f"  警告: 採点行が見つからない生成が {agg.unscored} 件。qb score を回したか")
    for stat in excluded:
        print(f"  識別力なし: {stat.case_id}（{stat.degenerate_kind}）")
    for dim in agg.dims:
        if not dim.measurable:
            print(f"  {dim.dim}: 識別力のあるケースが 0 件なので z を出していない")
        elif not dim.z_is_trusted:
            print(f"  {dim.dim}: 識別力のあるケースが {dim.discriminating_cases} 件。z は要注意")
    # stale・stale_only・uneven は集計値からは見えないので、標準エラーにも出す
    if agg.stale:
        print(
            f"  警告: 現行のケース定義と合わない生成が {agg.stale} 件。集計から除いた",
            file=sys.stderr,
        )
    if agg.unrecovered_errors:
        print(
            f"  警告: 再開しても成功していない生成失敗が {agg.unrecovered_errors} 件。"
            "qb run を回し直すこと",
            file=sys.stderr,
        )
    for case_id in agg.stale_only:
        print(
            f"  警告: 現行のケース定義で作った生成が 1 件も無いケース {case_id}。"
            "qb run で作り直すこと",
            file=sys.stderr,
        )
    for model in agg.stale_only_models:
        print(
            f"  警告: 現行のケース定義で作った生成が 1 件も無いモデル {model}。"
            "qb run で作り直すこと",
            file=sys.stderr,
        )
    if agg.undefined:
        # 終了コードには入れない。消したケースの行は追記専用の jsonl から消せない
        print(
            f"  警告: ケース定義に無い生成が {agg.undefined} 件。集計から除いた",
            file=sys.stderr,
        )
    unrun = _warn_unrun(agg.unrun_cases)
    _warn_split_spellings(agg.models)
    for item in agg.uneven:
        counts = ", ".join(f"{m}={n}" for m, n in sorted(item.n_by_model.items()))
        print(
            f"  警告: モデル間で件数が揃っていないケース {item.case_id}: {counts}", file=sys.stderr
        )
    # report.md と compare.md は書いたうえで、部分的な結果は成功として返さない
    incomplete = (
        agg.unscored
        or agg.stale_only
        or agg.stale_only_models
        or agg.uneven
        or unrun
        or agg.unrecovered_errors
    )
    return 1 if incomplete else 0


def _cmd_stability(args: argparse.Namespace) -> int:
    """**1 つの run だけを読む**（§14.1）。`_cmd_report` と同じ理由で結合しない。"""
    cases = load_cases(args.cases)
    store = RunStore(args.runs, args.run)
    if not store.dir.exists():
        print(f"run {args.run!r} は存在しない", file=sys.stderr)
        return 2

    result = stability(store, cases)
    out_dir = args.out / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "stability.md"
    path.write_text(render_stability.render(result), encoding="utf-8")
    print(f"{path}")
    unrun = _warn_unrun(result.unrun_cases)
    _warn_split_spellings(result.models)

    for dim in result.dims:
        if not dim.measurable:
            print(f"  {dim.dim}: 測っていない — {dim.why_not}")
            continue
        crossing = [m for m in dim.models if m.crosses_zero]
        print(
            f"  {dim.dim:<10} 観測 {dim.tasks} 件 / 最大幅 {dim.max_width:.2f}"
            f" / 0 をまたぐ {len(crossing)} 本"
        )
        # **z が 0 から離れているのにまたぐものだけ**を名指しする（§17.7）。
        # 全部並べると、主張になっていないものが同じ重みで並ぶ。
        # 判定は ModelStability.claim_collapsed に置いてある（ここで書くと検査できない）
        for model in sorted(crossing, key=lambda m: -abs(m.z_full)):
            if model.claim_collapsed:
                print(
                    f"    注意: {model.model} は z={model.z_full:+.2f}σ だが"
                    f" {model.z_min:+.2f} … {model.z_max:+.2f} に振れる"
                )
    # 未実行のケースは集計から黙って抜けている。部分的な結果として 1 を返す（`qb report` と同じ）
    return 1 if unrun else 0


def _cmd_lint(args: argparse.Namespace) -> int:
    cases = load_cases(args.cases)
    issues = lint(cases)
    for issue in issues:
        print(f"{issue.case_id}: [{issue.check}] {issue.message}", file=sys.stderr)
    print(f"ケース {len(cases)} 件 / 指摘 {len(issues)} 件")
    return 1 if issues else 0


def _cmd_gate_audit(args: argparse.Namespace) -> int:
    """**1 つの run だけを読む**（§14.1）。`_cmd_stability` と同じ形。

    **埋め込みは要る**が、`embeddings.jsonl` のキャッシュが効くので、
    同じ run に対しては追加の計算がほとんど無い（§19.7）。
    """
    cases = load_cases(args.cases)
    store = RunStore(args.runs, args.run)
    if not store.dir.exists():
        print(f"run {args.run!r} は存在しない", file=sys.stderr)
        return 2
    if not any(case.score.get("kind") == "ideate" for case in cases):
        print("ゲートを持つケースが無い", file=sys.stderr)
        return 2

    with store:
        embedder = CachedEmbedder(OllamaEmbedder(Ollama(args.host), args.embed_model), store)
        result = gate_audit(store, cases, embedder)
    out_dir = args.out / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "gate-audit.md"
    path.write_text(render_gateaudit.render(result), encoding="utf-8")
    print(f"{path}")

    for case in result.cases:
        if not case.measurable:
            # 黙って落とさない。表に出ないものは「効いていた」と読まれる
            print(f"  {case.case_id}: 測っていない — {case.why_not}")
            continue
        print(
            f"  {case.case_id:<28} AUC {case.auc:.3f}"
            f" / 対照の見逃し {case.control_leak:.1%}"
            f" / 現行の誤除外 {case.current_reject_rate:.1%}"
        )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    store = RunStore(args.runs, args.run)
    if not store.dir.exists():
        print(f"run {args.run!r} は存在しない", file=sys.stderr)
        return 2
    rows, report = store.generations()
    _, key_report = store.completed_keys()
    ok = [r for r in rows if not r.get("error")]
    print(f"run       : {args.run}")
    print(f"行数      : {report.total}（有効 {len(ok)} / 失敗 {len(rows) - len(ok)}）")
    if report.corrupt_tail:
        print("末尾      : 書きかけの行あり（次回に再実行される）")
    if report.has_warning:
        print(f"警告      : 途中に壊れた行が {report.corrupt_middle} 件")
    if key_report.missing_fields:
        # 黙って再生成されるだけだと、壊れた行が何度でも湧いていることに気づけない
        print(f"警告      : 完了キーの項目が欠けた行が {key_report.missing_fields} 件")
    for model in sorted({str(r.get("model")) for r in ok}):
        subset = [r for r in ok if r.get("model") == model]
        print(f"  {model:20} {len(subset):5} 件")
    return 0


_RESUMABLE = frozenset({"run", "score"})


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "score":
            return _cmd_score(args)
        if args.command == "report":
            return _cmd_report(args)
        if args.command == "stability":
            return _cmd_stability(args)
        if args.command == "gate-audit":
            return _cmd_gate_audit(args)
        if args.command == "status":
            return _cmd_status(args)
        if args.command == "lint-cases":
            return _cmd_lint(args)
    except CorruptMeta as exc:
        # 利用者が meta.json を直すか消すまで進めない。終了コード 1 は未完の結果と同じ扱い
        print(f"エラー: {exc}", file=sys.stderr)
        return 1
    except (
        CaseError,
        OllamaError,
        RunLocked,
        DigestDrift,
        ContextOverflow,
        InconsistentRun,
    ) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        # 再開の案内は、完了キーで続きから進める run・score だけに出す。
        # 他のコマンドで出すと、再実行しても何も再開しないのに再開できると読ませる
        if args.command in _RESUMABLE:
            print("\n中断した。同じ --run 名で再実行すると続きから再開する", file=sys.stderr)
        else:
            print("\n中断した", file=sys.stderr)
        return 130
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

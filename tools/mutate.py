#!/usr/bin/env python
"""ミューテーションテスト — ガードが**呼ばれている**ことを確認する。

カバレッジは「その行を通ったか」しか見ない。ガードを定数に置き換えても
テストが落ちなければ、そのガードには**呼び出しを検証するテストが無い**。
実際、`scorers/instruct.py` は行カバレッジ 100% のまま 1 件のガードが
無防備だった（S2 で発見）。

各変異は「この安全策を無効化したら」を 1 つずつ再現する。**全部落ちるのが正常。**
生き残りが出たら、テストを足すか——そのガードが冗長ならガードを消す
（S2 では言語判定の閾値が 2 箇所にあり、後者だった）。

    uv run python tools/mutate.py

対象文字列はソースと一致していなければならない。リファクタで「対象なし」が
出たら、**それは検証が効いていない**ということなので追随させる。
"""

import importlib.util
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent / "src" / "quirkbench"

#: 境界の変異は**別扱いにする**（FLB-QB-001 §12.10）。
#:
#: 理由は 2 つ。**① 走らせる場所が違う** — 境界テストは macOS でしか回らないので、
#: ubuntu の `checks` で回すと全部「落ちた」ことになり、変異が効いているのか
#: skip されただけなのか区別がつかない。**② 時間が桁違い** — 境界テストは
#: 実際に sandbox-exec を 20 回以上起動するので 1 変異あたり 30 秒を超える。
#: 通常の変異まで巻き込むと、検査そのものが回されなくなる。
FAST_ARGS = ["--deselect", "tests/test_sandbox.py"]
BOUNDARY_ARGS = ["tests/test_sandbox.py"]

M = [
    (
        "docsonly.py",
        "空の一覧を文書だけと判定する（取得失敗で sandbox が省かれる）",
        "    return bool(items) and all(is_doc(p) for p in items)",
        "    return all(is_doc(p) for p in items)",
    ),
    (
        "docsonly.py",
        "docs/ の前方一致を docs に緩める（docsfoo/ が文書になる）",
        '    return path.startswith("docs/") or path in DOC_FILES',
        '    return path.startswith("docs") or path in DOC_FILES',
    ),
    (
        "docsonly.py",
        "どれか 1 つが文書なら文書だけと判定する（混在でも sandbox が省かれる）",
        "    return bool(items) and all(is_doc(p) for p in items)",
        "    return bool(items) and any(is_doc(p) for p in items)",
    ),
    (
        "ollama.py",
        "接続断（OSError / HTTPException）を再試行の対象にしない",
        "            except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:",
        "            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:",
    ),
    (
        "ollama.py",
        "truncate: false を送らない（収まらないプロンプトを黙って切り詰めさせる）",
        '                "truncate": False,\n',
        "",
    ),
    (
        "ollama.py",
        "文脈超過の拒否を PromptTooLong にしない",
        '                    if path == "/api/generate" and _CONTEXT_REJECTION.encode() in body:',
        "                    if False:",
    ),
    (
        "runner.py",
        "PromptTooLong を ContextOverflow に変えない（失敗の行に埋もれる）",
        "        except PromptTooLong as exc:",
        "        except ZeroDivisionError as exc:",
    ),
    (
        "lint.py",
        "task の検査そのものを呼ばない",
        "    issues.extend(_lint_tasks(cases))\n",
        "",
    ),
    (
        "lint.py",
        "task が次元をまたいでも通す",
        "        if len(dims) > 1:",
        "        if False:",
    ),
    (
        "lint.py",
        "対訳の task が食い違っても通す",
        "        if other.task != case.task:",
        "        if False:",
    ),
    (
        "report/aggregate.py",
        "ゲートが落とした割合を集めない（削られたことが誰にも見えない）",
        '        rate = sub.get("offtopic_rate")',
        "        rate = None",
    ),
    (
        "report/aggregate.py",
        "ゲートを持たないケースにも 0 を入れる（測っていないのを 0 と書く）",
        "                gate_drop_by_model={\n                    m: sum(v) / len(v) for m, v in per_gate.get(case_id, {}).items()\n                },",
        "                gate_drop_by_model={m: 0.0 for m in by_model},",
    ),
    (
        "report/render_profile.py",
        "ゲートの表を出さない",
        "    out += _gate_table(agg, names)\n",
        "",
    ),
    (
        "report/render_profile.py",
        "ゲートを持たない run でも空の表を出す（測ったが 0 に読める）",
        "    if not gated:\n        return []",
        "    if False:\n        return []",
    ),
    (
        "report/stability.py",
        "z が 0 のモデルにも「振れる」と言う（振れていないのに）",
        "        if not self.crosses_zero or abs(self.z_full) <= Z_ZERO_EPSILON:",
        "        if not self.crosses_zero:",
    ),
    (
        "report/stability.py",
        "主張の大きさを振れ幅と比べない（0 付近のものまで名指しする）",
        "        return abs(self.z_full) >= self.width / 2",
        "        return True",
    ),
    (
        "report/stability.py",
        "0 判定の許容幅を外す（丸め誤差の符号で判定が変わる）",
        "        return self.z_min <= Z_ZERO_EPSILON and self.z_max >= -Z_ZERO_EPSILON",
        "        return self.z_min <= 0.0 <= self.z_max",
    ),
    (
        "report/stability.py",
        "採点されていないケースも観測に数える（恒等な複製が混ざる）",
        "        in_dim = [c for c in by_dim[dim] if c.id in scored_ids]",
        "        in_dim = list(by_dim[dim])",
    ),
    (
        "report/stability.py",
        "z が出なかった複製を黙って落とす（幅 0.00 = 安定に見せる）",
        "                else:\n                    missing[model] = missing.get(model, 0) + 1\n",
        "",
    ),
    (
        "report/stability.py",
        "複製が揃っていなくても測れたことにする",
        "            and all(m.complete for m in self.models)\n",
        "",
    ),
    (
        "report/stability.py",
        "測れなかった理由を 1 つに潰す（生成が無いのをケース不足と言う）",
        '            return "この run に採点済みの生成が無い"\n',
        "",
    ),
    (
        "report/stability.py",
        "生成の有無を見ずに測れることにする",
        "        observed = dim in observed_dims",
        "        observed = True",
    ),
    (
        "report/stability.py",
        "1 件抜きをやめる（全件のまま再集計する）",
        "            subset = [c for c in cases if not (c.dim == dim and c.task == dropped_task)]",
        "            subset = list(cases)",
    ),
    (
        "report/stability.py",
        "区間が 0 をまたぐ判定を無効化",
        "        return self.z_min <= Z_ZERO_EPSILON and self.z_max >= -Z_ZERO_EPSILON",
        "        return False",
    ),
    (
        "report/stability.py",
        "観測数をケース数で数える（task を無視）",
        "        tasks = sorted({c.task for c in in_dim})",
        "        tasks = [c.id for c in in_dim]",
    ),
    (
        "report/stability.py",
        "測れなかった次元を黙って落とす",
        "            result.skipped.append(dim)\n",
        "",
    ),
    (
        "report/stability.py",
        "観測 1 件でも jackknife を試みる",
        "MIN_TASKS_FOR_JACKKNIFE = 2",
        "MIN_TASKS_FOR_JACKKNIFE = 1",
    ),
    (
        "report/stability.py",
        "ケースの実効幅を最大値そのものにする",
        "                spread=max(values) - min(values),",
        "                spread=max(values),",
    ),
    (
        "report/stability.py",
        "ケース表を幅の降順に並べる（順位表にする）",
        "    return sorted(out, key=lambda c: (c.dim, c.case_id))",
        "    return sorted(out, key=lambda c: -c.spread)",
    ),
    (
        "report/stability.py",
        "全件の z を 0 に固定する",
        "                z_full=full_z.get(dim, {}).get(model, 0.0),",
        "                z_full=0.0,",
    ),
    (
        "report/render_stability.py",
        "0 をまたいだ印を出さない",
        '                        CROSS_MARK if model.crosses_zero else "",',
        '                        "",',
    ),
    (
        "parse.py",
        "フェンス行を前置きから除く処理を無効化",
        'preamble = strip_fence_lines(raw[:span_start]).strip() if fmt != "none" else ""',
        'preamble = raw[:span_start].strip() if fmt != "none" else ""',
    ),
    (
        "parse.py",
        "反復検出でフェンス記号を除く処理を無効化",
        "content = strip_fence_lines(raw)",
        "content = raw",
    ),
    (
        "textstats.py",
        "・ を仮名として数える",
        '    if code == 0x30FB:  # ・ は区切り記号。仮名に数えると箇条書きで比率が跳ねる\n        return "other"\n',
        "",
    ),
    (
        "parse.py",
        "抽出候補の形式検証を無効化（第一候補を無条件に採る）",
        "        ok = json_error is None and syntax_error is None",
        "        ok = True",
    ),
    (
        "parse.py",
        "未閉じフェンスを応答末尾のブロックから取る",
        "    if source_block is not None and not source_block.closed:",
        "    if blocks and not blocks[-1].closed:",
    ),
    (
        "textstats.py",
        "zh 判定の漢字連続長の要件を外す",
        "        and stats.max_kanji_run >= ZH_MIN_KANJI_RUN\n",
        "",
    ),
    (
        "textstats.py",
        "長周期の反復候補を無効化",
        "    periods += _long_period_candidates(text)",
        "",
    ),
    (
        "failures.py",
        "empty の短絡を無効化",
        '        return FailureReport(_ordered(tags), _ordered(applicable), {"visible_chars": 0})',
        "        pass",
    ),
    (
        "failures.py",
        "format 検証の成否に関わらず preamble を付ける",
        "        elif parsed.preamble:",
        "        if parsed.preamble:",
    ),
    (
        "failures.py",
        "打ち切り行でも incomplete を母数に入れる",
        '        if done_reason != "length":\n            applicable.add(INCOMPLETE)',
        "        applicable.add(INCOMPLETE)",
    ),
    (
        "failures.py",
        "宣言の有無に関わらず count_mismatch を母数に入れる",
        "    if count_spec:\n        applicable.add(COUNT_MISMATCH)",
        "    applicable.add(COUNT_MISMATCH)\n    if count_spec:",
    ),
    (
        "failures.py",
        "overlong を len(raw) で測る",
        "        if max_chars is not None and parsed.content_chars > int(max_chars):",
        "        if max_chars is not None and len(parsed.raw) > int(max_chars):",
    ),
    (
        "textstats.py",
        "言語判定の 20 文字下限を撤廃",
        '    if stats.letters < MIN_LETTERS_FOR_LANG:\n        return "unknown"\n',
        "",
    ),
    (
        "failures.py",
        "unknown を別言語として数える",
        '        if parsed.detected_lang != "unknown":\n            applicable |= {WRONG_LANGUAGE, ZH_LEAK}\n            if parsed.detected_lang != language:',
        "        if True:\n            applicable |= {WRONG_LANGUAGE, ZH_LEAK}\n            if parsed.detected_lang != language:",
    ),
    (
        "failures.py",
        "構造つきペイロードにも repeated を適用",
        '    if fmt == "none":\n        applicable.add(REPEATED)',
        "    if True:\n        applicable.add(REPEATED)",
    ),
    (
        "failures.py",
        "non_attempt を常に発火させる",
        "    if score == 0 and eval_count < int(min_tokens) and not truncated:",
        "    if True:",
    ),
    (
        "minischema.py",
        "未対応キーワードの検出を無効化",
        "    if unknown:\n        raise SchemaError(",
        "    if False:\n        raise SchemaError(",
    ),
    (
        "minischema.py",
        "bool を integer として通す",
        "        return isinstance(value, int) and not isinstance(value, bool)",
        "        return isinstance(value, int)",
    ),
    (
        "scoring.py",
        "採点済みスキップを無効化",
        "        if score_key in done:",
        "        if False:",
    ),
    ("scoring.py", "採点後の重複排除キー更新を削除", "        done.add(score_key)\n", ""),
    (
        "scoring.py",
        "未実装 kind を黙って握りつぶす",
        "            summary.unsupported[kind] = summary.unsupported.get(kind, 0) + 1",
        "            pass",
    ),
    (
        "keys.py",
        "完了キーの構成から要素を 1 つ落とす",
        '        options_hash=row["options_hash"],\n',
        '        options_hash="",\n',
    ),
    (
        "cases.py",
        "max_tokens >= num_predict の検出を無効化",
        "        if num_predict is not None and int(max_tokens) >= int(num_predict):",
        "        if False:",
    ),
    (
        "cases.py",
        "score.kind と failure.format の整合検査を無効化",
        '    if required is not None and failure.get("format") != required:',
        "    if False:",
    ),
    (
        "scorers/instruct.py",
        "schema 不合格でも expect 一致率を返す",
        "        score=rate if schema_ok else 0.0,",
        "        score=rate,",
    ),
    (
        "scorers/instruct.py",
        "scorer が失敗型の語彙を持つ（format_broken を append）",
        '                "expect_matched": 0,\n            },\n        )',
        '                "expect_matched": 0,\n            },\n            tags=("format_broken",),\n            applicable=("format_broken",),\n        )',
    ),
    (
        "keys.py",
        "キー項目の欠落チェックを無効化（None 入りキーを作る）",
        "    if any(row.get(field) is None for field in _KEY_FIELDS):\n        return None",
        "    if False:\n        return None",
    ),
    (
        "store.py",
        "キー項目が欠けた行を黙って捨てる",
        "                report.missing_fields += 1\n",
        "                pass\n",
    ),
    # ---- S4: ideate の代理指標（FLB-QB-001 §13）
    (
        "scorers/ideate.py",
        "埋め込み器の必須化を外す（ローカル計算に落ちる経路が開く）",
        '    if embedder is None:\n        raise EmbedderRequired(f"{case.id}: 代理指標の採点には embedder が要る")\n',
        "",
    ),
    (
        "scorers/ideate.py",
        "脱線ゲートを無効化（閾値 0 で全件が通る）",
        "OFFTOPIC_THRESHOLD = 0.35",
        "OFFTOPIC_THRESHOLD = 0.0",
    ),
    (
        "scorers/ideate.py",
        "形態フィルタの「文字が無い」判定を外す（数字だけの案が valid になる）",
        '    if stats.letters == 0:\n        return "no_letters"\n',
        "",
    ),
    (
        "scorers/ideate.py",
        "形態フィルタの長さ下限を外す",
        '    if len(text) < MIN_ITEM_CHARS:\n        return "too_short"\n',
        "",
    ),
    (
        "scorers/ideate.py",
        "valid_rate の分母を産出件数にする（1 案返して満点が取れる）",
        "    valid_rate = min(1.0, len(valid) / wanted) if wanted else 0.0",
        "    valid_rate = len(valid) / len(items) if items else 0.0",
    ),
    (
        "scorers/ideate.py",
        "coverage の対象に除外された案を含める（屑で被覆を稼げる）",
        '    coverage, missed = _coverage(valid, spec.get("coverage_terms"))',
        '    coverage, missed = _coverage(items, spec.get("coverage_terms"))',
    ),
    (
        "scorers/ideate.py",
        "合成を乗算から平均にする（多様性だけ高い出力が上がる）",
        "        score=valid_rate * coverage * diversity,",
        "        score=(valid_rate + coverage + diversity) / 3,",
    ),
    (
        "embed.py",
        "多様性の 2 件未満の扱いを 1.0 にする",
        "    if len(vectors) < 2:\n        return 0.0",
        "    if len(vectors) < 2:\n        return 1.0",
    ),
    (
        "embed.py",
        "ペアごとのクリップを外す（逆向きのペアが平均を押し上げる）",
        "            total += min(1.0, max(0.0, 1.0 - cosine(left, right)))",
        "            total += 1.0 - cosine(left, right)",
    ),
    (
        "embed.py",
        "cos が単位正規化を前提にする（別の埋め込みモデルで黙って壊れる）",
        "    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))\n    return dot / norm if norm else 0.0",
        "    return dot",
    ),
    (
        "embedcache.py",
        "本数の食い違いを黙って許す（案とベクトルの対応が 1 つずれる）",
        "            if len(vectors) != len(keys_missing):",
        "            if False:",
    ),
    (
        "keys.py",
        "埋め込み指紋から model_digest を外す（差し替え後も旧ベクトルを再利用）",
        '    return _sha256("|".join([model, model_digest, ollama_version]))',
        '    return _sha256("|".join([model, ollama_version]))',
    ),
    (
        "lint.py",
        "score.count と failure.count の一致検査を外す",
        "    elif score_count != failure_count:",
        "    elif False:",
    ),
    # ---- S5: レポートと判断の関門（FLB-QB-001 §14）
    (
        "report/aggregate.py",
        "識別力なしのケースも残差に入れる（難易度の相殺が壊れる）",
        "        usable = [c for c in in_dim if c.discriminating]",
        "        usable = list(in_dim)",
    ),
    (
        "report/aggregate.py",
        "σ が 0 でも z を 0 として返す（「測れていない」が「差が無い」に化ける）",
        "                z_by_model=({m: v / sd for m, v in residual_mean.items()} if sd > 0 else {}),",
        "                z_by_model={m: 0.0 for m in residual_mean},",
    ),
    (
        "report/aggregate.py",
        "σ を標本標準偏差にする（n が小さいとき z が縮む）",
        "        sd = statistics.pstdev(flat) if len(flat) > 1 else 0.0",
        "        sd = statistics.stdev(flat) if len(flat) > 1 else 0.0",
    ),
    (
        "report/aggregate.py",
        "識別力の判定を厳密比較にする（浮動小数の最下位ビットで誤判定）",
        "        discriminating = bool(values) and (max(values) - min(values)) >= SAME_SCORE_EPSILON",
        "        discriminating = bool(values) and len(set(values)) > 1",
    ),
    (
        "report/aggregate.py",
        "ceiling と floor の区別をやめる（次の手が同じになる）",
        '    if all(v >= 1.0 - SAME_SCORE_EPSILON for v in values):\n        return "ceiling"\n',
        "",
    ),
    (
        "report/aggregate.py",
        "run 内の digest ずれを見逃す",
        "    if drifted:",
        "    if False:",
    ),
    (
        "report/aggregate.py",
        "ollama のバージョンずれを見逃す",
        "    if len(versions) > 1:",
        "    if False:",
    ),
    (
        "report/aggregate.py",
        "採点行の無い生成を数えない（採点し直し忘れが見えなくなる）",
        "    return best, len(generations) - len(best)",
        "    return best, 0",
    ),
    (
        "report/aggregate.py",
        "読み出しで scorer_version を見ない（古い採点を採りうる）",
        '        rank = (int(row.get("scorer_version") or 0), str(row.get("ts") or ""))',
        '        rank = (0, str(row.get("ts") or ""))',
    ),
    (
        "report/aggregate.py",
        "check_hash の一致を見ない（現在のケース定義と違う採点を採る）",
        '        if case is None or row.get("check_hash") != case.check_hash:',
        "        if case is None:",
    ),
    (
        "report/aggregate.py",
        "tok/s を行ごとの平均にする（短い応答の速さを測る）",
        "                tokens_per_second=eval_count / (eval_ns / 1e9) if eval_ns else 0.0,",
        "                tokens_per_second=statistics.mean(\n"
        "                    [\n"
        '                        int(g.get("eval_count") or 0) / (int(g["eval_duration_ns"]) / 1e9)\n'
        "                        for g in rows\n"
        '                        if g.get("eval_duration_ns")\n'
        "                    ]\n"
        "                )\n"
        "                if eval_ns\n"
        "                else 0.0,",
    ),
    (
        "report/aggregate.py",
        "load を平均にする（最初の 1 件のモデルロードに引きずられる）",
        "                load_ms_median=statistics.median(loads) if loads else 0.0,",
        "                load_ms_median=statistics.mean(loads) if loads else 0.0,",
    ),
    (
        "report/aggregate.py",
        "対訳の相手が run に無くても ja_penalty を出す",
        "        if other is None:\n            continue\n",
        "",
    ),
    (
        "report/render_profile.py",
        "z が 1 ケースで決まっている印を消す",
        '    mark = "" if dim.z_is_trusted else UNTRUSTED_MARK',
        '    mark = ""',
    ),
    (
        "report/render_profile.py",
        "母数 0 を 0/0 として出す（0% と読める）",
        '                cells.append(f"{numer} / {denom}" if denom else NA)',
        '                cells.append(f"{numer} / {denom}")',
    ),
    (
        "report/render_profile.py",
        "候補階層を主表に混ぜる",
        "        tags = [t for t in agg.failure_counts if failures.TIER.get(t) == tier]",
        "        tags = list(agg.failure_counts)",
    ),
    (
        "report/render_compare.py",
        "フェンスの長さを本文に合わせない（生出力のフェンスで表示が壊れる）",
        '    marker = "`" * max(3, longest + 1)',
        '    marker = "```"',
    ),
    (
        "report/render_compare.py",
        "seed で絞らない（比較の条件が揃わない）",
        '        rows = [r for r in rows if r.get("seed") is not None and int(r["seed"]) == seed]',
        "        rows = list(rows)",
    ),
    # ---- S6: 残り 5 次元と、S5 が持ち越した欠陥（FLB-QB-001 §15）
    (
        "scorers/answer.py",
        "numeric で最初の数値を採る（問題文の数値を書くモデルに点が入る）",
        "    extracted = numbers[-1] if numbers else None",
        "    extracted = numbers[0] if numbers else None",
    ),
    (
        "scorers/answer.py",
        "numeric の許容差を無視する",
        "    hit = extracted is not None and abs(extracted - expect) <= tolerance",
        "    hit = extracted is not None and extracted == expect",
    ),
    (
        "scorers/answer.py",
        "exact の contains を equals と同じにする（長文脈が出力の素っ気なさを測る）",
        '    matched = contains if mode == "contains" else equals',
        "    matched = equals",
    ),
    (
        "scorers/answer.py",
        "exact の exclude を無視する（囮と正答を並べても正解になる）",
        "    hit = matched and not excluded",
        "    hit = matched",
    ),
    (
        "scorers/answer.py",
        "exact で正規化を掛けない（全角の揺れで不正解になる）",
        '    return unicodedata.normalize("NFKC", text).strip()',
        "    return text.strip()",
    ),
    (
        "scorers/answer.py",
        "bare_answer をスコアに入れる（reason が指示追従を測り始める）",
        '    return ScoreResult(\n        score=1.0 if hit else 0.0,\n        sub_metrics={\n            "extracted": extracted,',
        '    return ScoreResult(\n        score=1.0 if (hit and len(numbers) == 1) else 0.0,\n        sub_metrics={\n            "extracted": extracted,',
    ),
    (
        "scorers/extract.py",
        "json_keys で余分なキーを減点する（instruct と同じものを測り始める）",
        "        score=len(matched) / len(expect) if expect else 1.0,",
        "        score=(len(matched) / len(expect) if expect else 1.0)\n"
        "        * (1.0 if len(value) == len(expect) else 0.0),",
    ),
    (
        "scorers/extract.py",
        "json_keys が値の一致を見ない（キーがあるだけで正解になる）",
        "        if key in value and _equal(value[key], wanted):",
        "        if key in value:",
    ),
    (
        "lint.py",
        "contains の 4 文字下限を外す（短い答えが偶然一致する）",
        "            short = [str(v) for v in values if len(str(v).strip()) < MIN_CONTAINS_LENGTH]",
        "            short = []",
    ),
    (
        "lint.py",
        "exclude の 4 文字下限を外す（短い除外が正答まで落とす）",
        "    short = [v for v in normalized if len(v) < MIN_CONTAINS_LENGTH]",
        "    short = []",
    ),
    (
        "lint.py",
        "exclude が期待値に含まれても通す（正答そのものが不正解になる）",
        "    overlap = [b for b in normalized if any(w and b in w for w in wanted)]",
        "    overlap = []",
    ),
    (
        "lint.py",
        "equals に exclude を書いても通す",
        '    if mode != "contains":',
        "    if False:",
    ),
    (
        "lint.py",
        "プロンプトが num_ctx に収まるかの検査を外す（黙って切り詰められる）",
        "    if estimated <= budget:\n        return []",
        "    return []",
    ),
    (
        "lint.py",
        "長さの検査を longctx だけに掛ける（他の次元で伸ばすと切り詰められる）",
        "        issues.extend(_lint_context(case))",
        '        if case.dim == "longctx":\n            issues.extend(_lint_context(case))',
    ),
    (
        "runner.py",
        "プロンプトの切り詰めを実行時に見逃す",
        '        if error is None and used is not None and int(used) >= int(options["num_ctx"]):',
        "        if False:",
    ),
    (
        "report/aggregate.py",
        "ja_penalty の符号を逆にする（penalty が負で罰になる）",
        "                acc.setdefault(model, []).append(other.by_model[model] - value)",
        "                acc.setdefault(model, []).append(value - other.by_model[model])",
    ),
    (
        "scorers/ideate.py",
        "被覆の照合で大文字小文字を畳まない（英語で coverage が 0 に固定される）",
        "    return normalize(text).casefold()",
        "    return normalize(text)",
    ),
    (
        "report/render_profile.py",
        "モデル名の短縮で衝突を見ない（別ファミリの同サイズが同じ名前で並ぶ）",
        "    if len(set(short.values())) != len(models):\n        return {m: m for m in models}",
        "",
    ),
]

# --- S9: ゲート検査と `diversity` の崖（FLB-QB-001 §19）
M += [
    (
        "report/gateaudit.py",
        "AUC のタイを 0 で数える",
        "            elif p == c:\n                wins += 0.5",
        "            elif p == c:\n                wins += 0.0",
    ),
    (
        "report/gateaudit.py",
        "母数が空のとき nan ではなく無情報(0.5)を返す",
        "    if not positives or not controls:\n        return math.nan",
        "    if not positives or not controls:\n        return 0.5",
    ),
    (
        "report/gateaudit.py",
        "運用点の誤除外を切り上げる（目標を超えて落とす）",
        "    drop = int(len(ordered) * false_reject)",
        "    drop = math.ceil(len(ordered) * false_reject)",
    ),
    (
        "report/gateaudit.py",
        "閾値ちょうどの対照を見逃しに数えない（見逃しを少なく見せる）",
        "    leaked = sum(1 for c in controls if c >= threshold)",
        "    leaked = sum(1 for c in controls if c > threshold)",
    ),
    (
        "report/gateaudit.py",
        "対照が言語をまたぐのを許す（ゲートが実際より良く見える）",
        "        if other.dim == case.dim and other.lang == case.lang and other.task != case.task",
        "        if other.dim == case.dim and other.task != case.task",
    ),
    (
        "report/gateaudit.py",
        "対訳ペアを対照に含める（正例を対照として数える）",
        "        if other.dim == case.dim and other.lang == case.lang and other.task != case.task",
        "        if other.dim == case.dim and other.lang == case.lang",
    ),
    (
        "report/gateaudit.py",
        "測れなかったケースを黙って通す",
        "        return self.why_not is None",
        "        return True",
    ),
    (
        "scorers/ideate.py",
        "崖に落ちたことを記録しない",
        '            "diversity_floored": len(valid_vectors) < 2,',
        '            "diversity_floored": False,',
    ),
    (
        "report/render_profile.py",
        "崖の表を出さない",
        "    out += _floor_table(agg, names)\n",
        "",
    ),
]

# --- Issue #9: 部分的な結果を成功にしない（基盤失敗・stale・件数の不揃い・終了コード）
M += [
    (
        "scorers/code_gen.py",
        "基盤失敗を送出せず 0 点の採点結果にする",
        '    if verdict == "infra":\n',
        "    if False:\n",
    ),
    (
        "scoring.py",
        "基盤失敗を数えない（母数外の件数が誰にも見えない）",
        "            summary.infra += 1\n",
        "            summary.infra += 0\n",
    ),
    (
        "report/aggregate.py",
        "ハッシュの食い違う生成を stale と見なさない",
        "        if key in gen and gen[key] != current:",
        "        if False:",
    ),
    (
        "report/aggregate.py",
        "stale を集計から除かない",
        "    generations = {k: g for k, g in defined.items() if not is_stale(g, by_id)}",
        "    generations = defined",
    ),
    (
        "report/aggregate.py",
        "定義に無いケース（stability の部分集合）の行まで stale 扱いにする",
        "    if case is None:\n        return False\n    for key, current",
        "    if case is None:\n        return True\n    for key, current",
    ),
    (
        "report/aggregate.py",
        "件数が揃っていないケースを常に空にする",
        "        if len(set(counts.values())) > 1:",
        "        if False:",
    ),
    (
        "report/render_profile.py",
        "件数が揃っていないケースの表を出さない",
        "    out += _uneven_table(agg, names)\n",
        "",
    ),
    (
        "cli.py",
        "qb score が基盤失敗・未実装 kind でも 0 で終わる",
        "    incomplete = bool(summary.infra or summary.unsupported)",
        "    incomplete = False",
    ),
    (
        "cli.py",
        "qb score が定義の無い生成で失敗する（ケースを消した run が永久に 1 になる）",
        "    incomplete = bool(summary.infra or summary.unsupported)",
        "    incomplete = bool(summary.infra or summary.unsupported or summary.missing_cases)",
    ),
    (
        "report/aggregate.py",
        "外したモデルまで「現行の生成が無いモデル」として名指しする（外したあとも永久に 1 になる）",
        "        if not intended or m in intended\n",
        "        if True\n",
    ),
    (
        "report/aggregate.py",
        "置き換え済みの digest の失敗を現行の digest で照合しない（モデル更新後に永久に 1 になる）",
        '        current = digests.get(str(parts["model"])) or parts["model_digest"]',
        '        current = parts["model_digest"]',
    ),
    (
        "report/aggregate.py",
        "置き換え済みの digest の失敗を無条件に捨てる（作り直していない組の失敗が消える）",
        '        key = _keys.completion_key({**parts, "model_digest": current})\n',
        '        key = _keys.completion_key({**parts, "model_digest": current})\n'
        '        if current != parts["model_digest"]:\n            continue\n',
    ),
    (
        "store.py",
        "書きかけの行への追記で改行を足さない（新しい行が書きかけに飲まれる）",
        "            if _ends_mid_line(path):",
        "            if False:",
    ),
    (
        "store.py",
        "末尾が改行かを見ない（常に閉じない）",
        '            return handle.read(1) != b"\\n"',
        "            return False",
    ),
    (
        "store.py",
        "空のファイルにも先頭の改行を足す",
        "            if size == 0:\n                return False",
        "            if size == 0:\n                return True",
    ),
    (
        "store.py",
        "辞書でない行を rows に入れる（123 や null が行として通る）",
        "        if isinstance(row, dict):",
        "        if True:",
    ),
    (
        "store.py",
        "write_meta が fsync しない",
        "                os.fsync(handle.fileno())\n            os.replace(tmp_name, path)",
        "                pass\n            os.replace(tmp_name, path)",
    ),
    (
        "store.py",
        "write_meta が置き換えのあとに親ディレクトリを fsync しない",
        "                os.fsync(dir_fd)\n",
        "                pass\n",
    ),
    (
        "store.py",
        "write_meta が os.replace を使わず直接書く（途中で止まると meta.json が壊れる）",
        "            os.replace(tmp_name, path)",
        '            path.write_text(text, encoding="utf-8")',
    ),
    (
        "store.py",
        "write_meta が失敗時に一時ファイルを消さない",
        "            Path(tmp_name).unlink(missing_ok=True)\n            raise",
        "            raise",
    ),
    (
        "store.py",
        "辞書でない meta.json をそのまま返す",
        "        if not isinstance(meta, dict):",
        "        if False:",
    ),
    (
        "store.py",
        "壊れた meta.json のエラーにファイルのパスを入れない",
        'f"{path} が壊れていて読めない（{exc}）"',
        'f"meta.json が壊れていて読めない（{exc}）"',
    ),
    (
        "cli.py",
        "壊れた meta.json でも終了コード 1 にしない",
        "        return 1\n    except (\n        CaseError,",
        "        return 2\n    except (\n        CaseError,",
    ),
    (
        "runner.py",
        "qb run が対象のケース ID を meta.json に記録しない",
        '        "case_ids": sorted({case.id for case in cases}),\n',
        "",
    ),
    (
        "runner.py",
        "対象の記録を、サーバに問い合わせる前に書かない（取得の待ちで止まると残らない）",
        "    store.write_meta(meta)\n    known_digests",
        "    known_digests",
    ),
    (
        "runner.py",
        "対象のケース ID を上書きせず前回の分と合わせる",
        '"case_ids": sorted({case.id for case in cases}),',
        '"case_ids": sorted({case.id for case in cases} | set(previous_meta.get("case_ids") or [])),',
    ),
    (
        "report/aggregate.py",
        "記録された case_ids を読まない（中断した run が見つからない）",
        '        meta.get("case_ids"),\n',
        "        None,\n",
    ),
    (
        "report/aggregate.py",
        "case_ids の型を確かめない",
        "    if not isinstance(recorded, list) or not intended:",
        "    if not intended:",
    ),
    (
        "report/aggregate.py",
        "stale_only が名指しするケースを unrun_cases にも出す（二重報告）",
        "        if case_id not in by_id or case_id in skip_cases:",
        "        if case_id not in by_id:",
    ),
    (
        "report/aggregate.py",
        "uneven が件数を示した組を unrun_cases にも出す（二重報告）",
        "            and (case_id, m) not in skip_pairs\n",
        "",
    ),
    (
        "report/aggregate.py",
        "uneven に出たケースを丸ごと除く（uneven に載らないモデルの欠落が消える）",
        "        skip_cases=set(stale_only),",
        "        skip_cases=set(stale_only) | {u.case_id for u in result.uneven},",
    ),
    (
        "report/aggregate.py",
        "定義に無い記録済みケースを unrun_cases に出す",
        "        if case_id not in by_id or case_id in skip_cases:",
        "        if case_id in skip_cases:",
    ),
    (
        "report/aggregate.py",
        "stale_only_models が名指しするモデルを unrun_cases にも出す（全ケースに並ぶ）",
        "            for m in intended - skip_models",
        "            for m in intended",
    ),
    (
        "report/aggregate.py",
        "生成失敗のある組を unrun_cases にも出す（unrecovered_errors と二重）",
        " and (case_id, m) not in failed",
        "",
    ),
    (
        "report/aggregate.py",
        "成功した生成のある組も unrun_cases に出す",
        "            if (case_id, m) not in have\n",
        "            if True\n",
    ),
    (
        "cli.py",
        "qb report が生成されなかったケースだけでは失敗しない",
        "        or unrun\n",
        "",
    ),
    (
        "cli.py",
        "qb report が生成されなかったケースを標準エラーに出さない",
        "    for unrun in unrun_cases:\n",
        "    for unrun in []:\n",
    ),
    (
        "report/render_profile.py",
        "report.md に生成されなかったケースを出さない",
        "    if agg.unrun_cases:\n",
        "    if False:\n",
    ),
    (
        "cli.py",
        "qb report が部分的な結果でも常に 0 で終わる",
        "        or agg.unrecovered_errors\n    )\n    return 1 if incomplete else 0",
        "        or agg.unrecovered_errors\n    )\n    return 0",
    ),
    (
        "cli.py",
        "qb report が stale_only を終了コードに入れない",
        "        or agg.stale_only\n",
        "",
    ),
    (
        "cli.py",
        "qb report が stale の件数だけで失敗する（作り直し後も永久に 1）",
        "        or agg.stale_only\n",
        "        or agg.stale\n",
    ),
    (
        "cli.py",
        "qb report が件数の不揃いだけでは失敗しない",
        "        or agg.uneven\n",
        "",
    ),
    (
        "cli.py",
        "qb report が採点行の無い生成だけでは失敗しない",
        "        agg.unscored\n        or agg.stale_only\n",
        "        agg.stale_only\n",
    ),
    (
        "cli.py",
        "qb report が stale を標準エラーに出さない",
        "    if agg.stale:\n",
        "    if False:\n",
    ),
    (
        "cli.py",
        "qb report が stale_only のケースを標準エラーに出さない",
        "    for case_id in agg.stale_only:\n",
        "    for case_id in []:\n",
    ),
    (
        "cli.py",
        "qb report が pick_seed に cases を渡さず stale の seed を選ぶ",
        "pick_seed(store, cases)",
        "pick_seed(store, [])",
    ),
    (
        "report/aggregate.py",
        "stale_only を常に空にする",
        "    stale_only = sorted(\n        ({str(g",
        "    stale_only = sorted(\n        set[str]() and ({str(g",
    ),
    (
        "report/aggregate.py",
        "stale_only に現行の生成があるケースまで入れる",
        " | stale_failed_ids) - current_ids\n",
        " | stale_failed_ids)\n",
    ),
    (
        "report/aggregate.py",
        "定義に無いケースの行を集計に残す（未採点と整合検査に混ざる）",
        '    defined = {k: g for k, g in ok.items() if str(g.get("case_id")) in by_id}',
        "    defined = ok",
    ),
    (
        "report/aggregate.py",
        "stale_only_models を常に空にする（作り直していないモデルが列ごと黙って消える）",
        "        for m in stale_models - current_models\n",
        "        for m in set[str]()\n",
    ),
    (
        "report/aggregate.py",
        "古い定義での失敗行しか無いモデルを名指ししない（列ごと消える）",
        "for g in stale_rows} | stale_failed_models",
        "for g in stale_rows}",
    ),
    (
        "cli.py",
        "qb report が stale_only_models を終了コードに入れない",
        "        or agg.stale_only_models\n",
        "",
    ),
    (
        "cli.py",
        "qb report が現行の生成の無いモデルを標準エラーに出さない",
        "    for model in agg.stale_only_models:\n",
        "    for model in []:\n",
    ),
    (
        "cli.py",
        "qb report が定義に無い生成の件数を標準エラーに出さない",
        "    if agg.undefined:\n",
        "    if False:\n",
    ),
    (
        "report/render_profile.py",
        "stale_only のケースを冒頭に出さない",
        "    if agg.stale_only:\n",
        "    if False:\n",
    ),
    (
        "report/render_compare.py",
        "比較ビューが stale の応答を並べる",
        '        if not r.get("error") and str(r.get("case_id")) in by_id and not is_stale(r, by_id)',
        '        if not r.get("error") and str(r.get("case_id")) in by_id',
    ),
    (
        "report/render_compare.py",
        "pick_seed が stale 行の seed も選ぶ",
        "        and not is_stale(r, by_id)\n        and (s :=",
        "        and (s :=",
    ),
    (
        "report/gateaudit.py",
        "ゲート監査が stale の案も AUC の材料に入れる",
        '        if case is None or row.get("error") or is_stale(row, by_id):',
        '        if case is None or row.get("error"):',
    ),
    (
        "report/render_compare.py",
        "pick_seed が定義に無いケースの seed も選ぶ（比較ビューが空になる）",
        '        and str(r.get("case_id")) in by_id\n        and not is_stale(r, by_id)\n',
        "        and not is_stale(r, by_id)\n",
    ),
    (
        "cli.py",
        "qb report が件数の不揃いを標準エラーに出さない",
        "    for item in agg.uneven:\n",
        "    for item in []:\n",
    ),
    (
        "cli.py",
        "qb report が回復していない生成失敗だけでは失敗しない",
        "        or agg.unrecovered_errors\n",
        "",
    ),
    (
        "cli.py",
        "qb report が回復していない生成失敗を標準エラーに出さない",
        "    if agg.unrecovered_errors:\n",
        "    if False:\n",
    ),
    (
        "cli.py",
        "qb score が基盤失敗の理由を出さない",
        "        for reason, count in sorted(summary.infra_details.items()):",
        "        for reason, count in []:",
    ),
    (
        "cli.py",
        "qb score が理由の空の基盤失敗に「理由なし」を出さない",
        "reason or '理由なし'",
        "reason",
    ),
    (
        "scoring.py",
        "基盤失敗の理由を数えない",
        "            summary.infra_details[reason] = summary.infra_details.get(reason, 0) + 1\n",
        "            pass\n",
    ),
    (
        "scoring.py",
        "過去の基盤失敗の 0 点行を採点済みとして飛ばす",
        '        if not row.get("error") and not scorers.is_infra_score_row(row)',
        '        if not row.get("error")',
    ),
    (
        "scorers/__init__.py",
        "基盤失敗の 0 点行を判定しない",
        '    return isinstance(sub, dict) and sub.get("verdict") == "infra"',
        "    return False",
    ),
    (
        "report/aggregate.py",
        "集計が過去の基盤失敗の 0 点行を拾う",
        "        if scorers.is_infra_score_row(row):",
        "        if False:",
    ),
    (
        "report/aggregate.py",
        "古い定義での失敗行しか無いケースを名指ししない（どこにも現れずに消える）",
        "| stale_failed_ids) - current_ids",
        ") - current_ids",
    ),
    (
        "report/aggregate.py",
        "定義に無いケースの古い失敗行まで名指しする",
        'if r.get("error") and str(r.get("case_id")) in by_id and is_stale(r, by_id)',
        'if r.get("error") and is_stale(r, {**by_id, str(r.get("case_id")): cases[0]})',
    ),
    (
        "report/aggregate.py",
        "回復していない生成失敗を常に 0 にする",
        "unrecovered_errors=_count_unrecovered(raw, by_id, intended, digests),",
        "unrecovered_errors=0,",
    ),
    (
        "report/aggregate.py",
        "成功が 1 件も無いモデルの失敗行まで数える（外したモデルで report が永久に失敗する）",
        "        if model is not None and str(model) not in present | intended:",
        "        if False:",
    ),
    (
        "report/aggregate.py",
        "直近の実行が対象にしたモデルの全件失敗を数えない（欠けた比較が成功になる）",
        "not in present | intended:",
        "not in present:",
    ),
    (
        "report/aggregate.py",
        "成功行のある失敗行まで回復していないと数える",
        "        if key not in succeeded:",
        "        if True:",
    ),
    (
        "report/aggregate.py",
        "キーの作れない失敗行を数えない",
        "            unkeyed += 1",
        "            unkeyed += 0",
    ),
    (
        "report/aggregate.py",
        "stale な失敗行も回復していないと数える",
        "        if is_stale(r, by_id):\n            continue\n        model = r.get",
        "        model = r.get",
    ),
    (
        "report/aggregate.py",
        "ケース定義に無い失敗行も回復していないと数える",
        '        if not r.get("error") or str(r.get("case_id")) not in by_id:',
        '        if not r.get("error"):',
    ),
    (
        "report/aggregate.py",
        "同じキーの失敗を 1 件にまとめず行ごとに数える",
        "    return len(pending) + unkeyed",
        '    return len(pending) + unkeyed + sum(1 for r in raw if r.get("error")) - len(pending)',
    ),
    (
        "report/render_profile.py",
        "冒頭に回復していない生成失敗を書かない",
        '        f"- 再開しても成功していない生成失敗: **{agg.unrecovered_errors}** 件",\n',
        "",
    ),
    (
        "report/render_profile.py",
        "件数の表の説明が採点済みの件数と書かない",
        "件数は採点済みの生成の件数",
        "件数は生成の件数",
    ),
]

# --- Issue #11: 採点器の穴（符号・語の境界・JSON の候補・番号の装飾）
M += [
    (
        "parse.py",
        "閉じていない候補の先を探す（括弧の対応が崩れた先の、文字列の中を拾う）",
        "        if not found[2]:",
        "        if False:",
    ),
    (
        "parse.py",
        "通らなかった候補の内側を探す（文字列の中身や説明の例が答えになる）",
        "        begin = found[1]",
        "        begin = found[0] + 1",
    ),
    (
        "parse.py",
        "最後を採る抽出で、全文から JSON を探し直す（最後のフェンスが最初に巻き戻る）",
        '        if fmt == "json" and block is None and best is not None:',
        "        if False:",
    ),
    (
        "parse.py",
        "最後を採る抽出で、同じ領域の 2 つ目の候補まで歩く",
        "                best = candidate\n",
        "                best = candidate\n                continue\n",
    ),
    (
        "scorers/answer.py",
        "ハイフンの判定を外す（2024-05-17 が -5, -17 になる）",
        r'_NUMBER_RE = re.compile(r"(?:(?<![0-9A-Za-z)])-|\+)?\d[\d,]*(?:\.\d+)?")',
        r'_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")',
    ),
    (
        "scorers/answer.py",
        "閉じ括弧の直後のハイフンを負号にする（(1+2)-3）",
        r"(?<![0-9A-Za-z)])-",
        r"(?<![0-9A-Za-z])-",
    ),
    (
        "scorers/answer.py",
        "数字の直後のハイフンを負号にする（1000-150=850）",
        r"(?<![0-9A-Za-z)])-",
        r"(?<![A-Za-z)])-",
    ),
    (
        "scorers/answer.py",
        "英字の直後のハイフンを負号にする（Step-1 が -1 になる）",
        r"(?<![0-9A-Za-z)])-",
        r"(?<![0-9)])-",
    ),
    (
        "scorers/answer.py",
        "U+2212 の置き換えを外す（−850 が正の 850 になる）",
        '.replace(_MINUS_SIGN, "-")',
        "",
    ),
    (
        "scorers/ideate.py",
        "語頭の境界を外す（fee が coffee に当たる）",
        '    head = r"(?<![0-9a-zA-Z])" if _is_ascii_alnum(term[0]) else ""',
        '    head = ""',
    ),
    (
        "scorers/ideate.py",
        "語尾の境界を外す（rent が rental に当たる）",
        '    tail = _INFLECTION + r"(?![0-9a-zA-Z])" if _is_ascii_alnum(term[-1]) else ""',
        '    tail = ""',
    ),
    (
        "scorers/ideate.py",
        "語尾の後ろの境界だけを外す（fee が feel に当たる）",
        '    tail = _INFLECTION + r"(?![0-9a-zA-Z])" if _is_ascii_alnum(term[-1]) else ""',
        '    tail = _INFLECTION if _is_ascii_alnum(term[-1]) else ""',
    ),
    (
        "scorers/ideate.py",
        "語尾の活用を許さない（fees・lighting が当たらない）",
        '_INFLECTION = r"(?:\'s|es|ed|ing|s)?"',
        '_INFLECTION = r""',
    ),
    (
        "scorers/ideate.py",
        "語尾に裸の d を許す（fee が feed に当たる）",
        '_INFLECTION = r"(?:\'s|es|ed|ing|s)?"',
        '_INFLECTION = r"(?:\'s|es|ed|ing|s|d)?"',
    ),
    (
        "scorers/ideate.py",
        "ASCII 以外の文字も英数字として境界を掛ける（日本語の語が当たらなくなる）",
        "    return ch.isascii() and ch.isalnum()",
        "    return ch.isalnum()",
    ),
    (
        "scorers/ideate.py",
        "語を re.escape しない（句読点がメタ文字になる）",
        "re.escape(term)",
        "term",
    ),
    (
        "parse.py",
        "通らない候補を飛ばさない（最初の括弧だけを候補にする）",
        "    while len(spans) < MAX_JSON_CANDIDATES:",
        "    while not spans:",
    ),
    (
        "parse.py",
        "候補の数に上限を置かない（括弧だけの応答で二乗に増える）",
        "MAX_JSON_CANDIDATES = 64",
        "MAX_JSON_CANDIDATES = 10**9",
    ),
    (
        "parse.py",
        "どれも通らないとき最後の候補を採る（従来は最初の候補）",
        "            if first is None:\n                first = candidate\n",
        "            first = candidate\n",
    ),
    (
        "parse.py",
        "採った候補の位置を span に使わない（前置きが括弧の分だけ狂う）",
        "                offset + start,\n                offset + end,\n",
        "                offset,\n                offset + end,\n",
    ),
    (
        "parse.py",
        "閉じていない候補の unclosed を付けない",
        '            structure_unclosed = ["json"] if not closed else []',
        "            structure_unclosed = []",
    ),
    (
        "textstats.py",
        "番号の前の強調記号を許さない（**1.** a が数えられない）",
        r"(?:[-*+][ \t]+)?(?:\*\*|__)?[(（]",
        r"(?:[-*+][ \t]+)?[(（]",
    ),
    (
        "textstats.py",
        "番号の前の箇条書き記号を許さない（- 1. a が数えられない）",
        r"(?:[-*+][ \t]+)?(?:\*\*|__)?[(（]",
        r"(?:\*\*|__)?[(（]",
    ),
    (
        "textstats.py",
        "区切りの直後の強調記号を読み飛ばさない（本文に ** が残る）",
        r'r"(?:(?:\*\*|__)(?=\s))?\s*(\S.*?)[ \t]*$",',
        r'r"\s*(\S.*?)[ \t]*$",',
    ),
    (
        "textstats.py",
        "区切りの直後の強調を後ろの空白なしでも読み飛ばす（本文の強調が削れる）",
        r"(?:(?:\*\*|__)(?=\s))?",
        r"(?:(?:\*\*|__))?",
    ),
    (
        "textstats.py",
        "__ の強調を許さない（__1.__ a が数えられない）",
        r"(?:\*\*|__)?[(（]",
        r"(?:\*\*)?[(（]",
    ),
]

# --- Issue #19: cli と render_gateaudit の出力・終了コード
M += [
    (
        "report/render_gateaudit.py",
        "ゲート監査の表が欠けた割合を nan% と書く（測っていないものが数字に見える）",
        '    return NA if math.isnan(value) else f"{value:.1%}"',
        '    return f"{value:.1%}"',
    ),
    (
        "report/render_gateaudit.py",
        "ゲート監査の表が対照 0 件をダッシュにせず 0 と書く",
        "str(case.controls) if case.controls else NA",
        "str(case.controls)",
    ),
    (
        "report/render_gateaudit.py",
        "ゲート監査が測れなかったケースの節を出さない",
        "    out += _skipped(result)\n",
        "",
    ),
    (
        "report/render_gateaudit.py",
        "ゲート監査が測れたケースを「測っていないもの」に並べる",
        "    unmeasured = [c for c in result.cases if not c.measurable]",
        "    unmeasured = [c for c in result.cases if c.measurable]",
    ),
    (
        "report/render_gateaudit.py",
        "ゲート監査の AUC を小数 2 桁に丸める",
        "def _num(value: float, digits: int = 3) -> str:",
        "def _num(value: float, digits: int = 2) -> str:",
    ),
    (
        "cli.py",
        "qb score が規約違反のケースでも採点を始める",
        '    if issues:\n        print("ケース定義が規約を満たしていない:"',
        '    if False:\n        print("ケース定義が規約を満たしていない:"',
    ),
    (
        "cli.py",
        "qb score が陽性対照の失敗でも採点を続ける",
        "        if broken:\n",
        "        if False:\n",
    ),
    (
        "cli.py",
        "qb score が --unsafe-no-sandbox の記録を meta に残さない",
        '"skipped(unsafe)" if args.unsafe_no_sandbox else "pass"',
        '"pass"',
    ),
    (
        "cli.py",
        "qb gate-audit が存在しない run で 0 を返す",
        '        print(f"run {args.run!r} は存在しない", file=sys.stderr)\n'
        "        return 2\n    if not any(case.score",
        '        print(f"run {args.run!r} は存在しない", file=sys.stderr)\n'
        "        return 0\n    if not any(case.score",
    ),
    (
        "cli.py",
        "qb stability が崩れた主張を z の小さい順に並べる",
        "key=lambda m: -abs(m.z_full)",
        "key=lambda m: abs(m.z_full)",
    ),
    (
        "cli.py",
        "qb stability が崩れていないモデルにも注意を出す",
        "            if model.claim_collapsed:\n",
        "            if True:\n",
    ),
    (
        "cli.py",
        "qb status が途中の壊れた行の警告を出さない",
        "    if report.has_warning:\n",
        "    if False:\n",
    ),
    (
        "cli.py",
        "qb score が実行器を score_run に渡さない",
        "store, cases, executor=executor, embedder=embedder, fingerprint=fingerprint",
        "store, cases, executor=None, embedder=embedder, fingerprint=fingerprint",
    ),
    (
        "cli.py",
        "qb score が埋め込み器を score_run に渡さない",
        "store, cases, executor=executor, embedder=embedder, fingerprint=fingerprint",
        "store, cases, executor=executor, embedder=None, fingerprint=fingerprint",
    ),
    (
        "cli.py",
        "qb score が実行器の指紋を score_run に渡さない",
        "store, cases, executor=executor, embedder=embedder, fingerprint=fingerprint",
        'store, cases, executor=executor, embedder=embedder, fingerprint=""',
    ),
    (
        "cli.py",
        "qb status が存在しない run で 0 を返す",
        '        print(f"run {args.run!r} は存在しない", file=sys.stderr)\n        return 2\n    rows, report',
        '        print(f"run {args.run!r} は存在しない", file=sys.stderr)\n        return 0\n    rows, report',
    ),
    (
        "cli.py",
        "qb status が存在しない run を stdout に出す",
        '        print(f"run {args.run!r} は存在しない", file=sys.stderr)\n        return 2\n    rows, report',
        '        print(f"run {args.run!r} は存在しない")\n        return 2\n    rows, report',
    ),
    (
        "cli.py",
        "qb lint-cases などの中断にも再開の案内を出す",
        "        if args.command in _RESUMABLE:\n",
        "        if True:\n",
    ),
    (
        "cli.py",
        "qb run・score の中断に再開の案内を出さない",
        "        if args.command in _RESUMABLE:\n",
        "        if False:\n",
    ),
    (
        "cli.py",
        "qb score の中断に再開の案内を出さない（再開できるコマンドの集合から外す）",
        '_RESUMABLE = frozenset({"run", "score"})',
        '_RESUMABLE = frozenset({"run"})',
    ),
    (
        "cli.py",
        "qb run の中断に再開の案内を出さない（再開できるコマンドの集合から外す）",
        '_RESUMABLE = frozenset({"run", "score"})',
        '_RESUMABLE = frozenset({"score"})',
    ),
    (
        "cli.py",
        "qb が中断を 130 で返さない",
        "        return 130\n",
        "        return 1\n",
    ),
]

# --- Issue #27: モデル名の表記ゆれで同じモデルを二重に測らない
M += [
    (
        "runner.py",
        "打った名前をそのまま記録に使う（解決後の名前に正規化しない）",
        "        model = _recorded_name(info.name, set(known_digests) | completed_models)",
        "        model = typed",
    ),
    (
        "runner.py",
        "タグなしを :latest にそろえない（旧表記と照合できない）",
        '    return name if has_tag(name) else f"{name}:latest"',
        "    return name",
    ),
    (
        "runner.py",
        "解決後の名前が記録済みでも旧表記を優先する",
        "    if name in recorded:",
        "    if False:",
    ),
    (
        "runner.py",
        "表記の正規化で一致しない記録済みの名前も流用する",
        "        if _with_tag(candidate) == _with_tag(name):",
        "        if True:",
    ),
    (
        "runner.py",
        "表記違いの記録済みの名前を流用しない（digest の検査を素通りして 2 行になる）",
        "        if _with_tag(candidate) == _with_tag(name):",
        "        if False:",
    ),
    (
        "runner.py",
        "記録済みの生成のモデル名を照合に使わない",
        "    completed_models = {key[0] for key in completed}",
        "    completed_models: set[str] = set()",
    ),
    (
        "runner.py",
        "同じ呼び出しの重複をまとめない（同じモデルを 2 回測る）",
        "        if model in infos:",
        "        if False:",
    ),
    (
        "runner.py",
        "打った名前の並びで生成を回す（まとめた重複も回す）",
        "    work = plan_work(cases, list(infos), repeats, base_seed)",
        "    work = plan_work(cases, models, repeats, base_seed)",
    ),
    (
        "runner.py",
        "まとめていなくても知らせる",
        "    if merged:",
        "    if True:",
    ),
    (
        "runner.py",
        "まとめた知らせを stderr ではなく stdout に出す",
        "    notify: Callable[[str], None] = _stderr,",
        "    notify: Callable[[str], None] = print,",
    ),
    (
        "runner.py",
        "問い合わせ前の meta を打った名前のまま書く（中断で report が未生成と誤警告する）",
        "            for label in (_recorded_name(m, planned) for m in models)",
        "            for label in models",
    ),
    (
        "runner.py",
        "問い合わせ前の照合に完了キーのモデル名を使わない",
        '    planned = completed_models | set(previous_meta.get("model_digests") or {}) | set(known_models)',
        '    planned = set(previous_meta.get("model_digests") or {}) | set(known_models)',
    ),
    (
        "runner.py",
        "問い合わせ前の照合に model_digests を使わない",
        '    planned = completed_models | set(previous_meta.get("model_digests") or {}) | set(known_models)',
        "    planned = completed_models | set(known_models)",
    ),
    (
        "runner.py",
        "問い合わせ前の照合に meta.models のキーを使わない",
        '    planned = completed_models | set(previous_meta.get("model_digests") or {}) | set(known_models)',
        '    planned = completed_models | set(previous_meta.get("model_digests") or {})',
    ),
    (
        "ollama.py",
        "タグの判定でレジストリのポートをタグとみなす",
        '    last = model.rsplit("/", 1)[-1]',
        "    last = model",
    ),
    (
        "ollama.py",
        "model_info がタグの判定を共有しない（ポート付きの名前を :latest に解決しない）",
        '        candidates = [model] if has_tag(model) else [model, f"{model}:latest"]',
        '        candidates = [model] if ":" in model else [model, f"{model}:latest"]',
    ),
    (
        "report/render_profile.py",
        ":latest をタグとして縮める（表示名が latest になる）",
        "    if is_latest:\n        return model.removesuffix(LATEST_TAG)\n",
        "",
    ),
    (
        "report/render_profile.py",
        ":latest とサイズのタグが混ざっても縮める（3b のファミリが読めない）",
        "    if latest and sized:",
        "    if False:",
    ),
    (
        "report/render_profile.py",
        ":latest をサイズのタグとして数える",
        '    sized = [m for m in models if tag_of(m) not in (None, "latest")]',
        "    sized = [m for m in models if tag_of(m) is not None]",
    ),
    (
        "report/render_profile.py",
        "サイズのタグへの短縮をしない（ポート付きの名前の列名が元のまま）",
        "    return (tag_of(model) or model) if is_sized else model",
        "    return model",
    ),
    (
        "ollama.py",
        "has_tag が tag_of と別の規則になる（ポートをタグとみなす）",
        "    return tag_of(model) is not None",
        '    return ":" in model',
    ),
    (
        "runner.py",
        "注記に最初に打った名前を出さない",
        "        f\"{', '.join(names)} -> {model}\" for model, names in typed_names.items() if len(names) > 1",
        '        f"{names[-1]} -> {model}" for model, names in typed_names.items() if len(names) > 1',
    ),
    (
        "runner.py",
        "注記に 1 回しか打っていない名前も出す",
        "for model, names in typed_names.items() if len(names) > 1",
        "for model, names in typed_names.items() if len(names) > 0",
    ),
    (
        "runner.py",
        "表記ゆれの判定が :latest を補わない",
        "        groups.setdefault(_with_tag(name), []).append(name)",
        "        groups.setdefault(name, []).append(name)",
    ),
    (
        "runner.py",
        "同じ表記だけの組も 2 表記として扱う",
        "    return [names for names in groups.values() if len(set(names)) > 1]",
        "    return [names for names in groups.values() if len(names) > 0]",
    ),
    (
        "cli.py",
        "qb report が同じモデルの 2 表記を警告しない",
        "    _warn_split_spellings(agg.models)",
        "    _warn_split_spellings([])",
    ),
    (
        "cli.py",
        "qb stability が同じモデルの 2 表記を警告しない",
        "    _warn_split_spellings(result.models)",
        "    _warn_split_spellings([])",
    ),
    (
        "report/render_stability.py",
        "stability.md に未実行のケースを書かない",
        "    out += _unrun_section(result)\n",
        "",
    ),
    (
        "report/render_stability.py",
        "未実行のケースが無くても節を書く",
        "    if not result.unrun_cases:\n        return []\n",
        "",
    ),
    (
        "cli.py",
        "qb score が採点条件の違いを警告しない",
        "            _warn_condition_drift(list(zip(groups, skipped_by_group, strict=True)), meta)",
        "            pass",
    ),
    (
        "cli.py",
        "qb score が採点 0 件でも条件の違いを警告する",
        "        if summary.scored > 0:\n            _warn_condition_drift(",
        "        if True:\n            _warn_condition_drift(",
    ),
    (
        "cli.py",
        "qb score が条件の同じ項目も違うとして警告する",
        "if key in meta and meta[key] != value\n",
        "if key in meta\n",
    ),
    (
        "cli.py",
        "qb score が違う項目が無くても警告する",
        "        if skipped > 0 and changed:",
        "        if skipped > 0:",
    ),
    (
        "cli.py",
        "qb score がその組を使うスキップが無くても警告する",
        "        if skipped > 0 and changed:",
        "        if changed:",
    ),
    (
        "cli.py",
        "qb score が実行器の組のスキップ件数に採点器を区別しない合計を使う",
        "            skipped_by_group.append(summary.skipped_exec)",
        "            skipped_by_group.append(summary.skipped)",
    ),
    (
        "cli.py",
        "qb score が埋め込みの組のスキップ件数に採点器を区別しない合計を使う",
        "            skipped_by_group.append(summary.skipped_embed)",
        "            skipped_by_group.append(summary.skipped)",
    ),
    (
        "scoring.py",
        "実行器を使うスキップを数えない",
        '            summary.skipped_exec += kind == "pytest"',
        "            summary.skipped_exec += False",
    ),
    (
        "scoring.py",
        "実行器を使わないスキップも実行器の件数に入れる",
        '            summary.skipped_exec += kind == "pytest"',
        "            summary.skipped_exec += True",
    ),
    (
        "scoring.py",
        "埋め込みを使うスキップを数えない",
        '            summary.skipped_embed += kind == "ideate"',
        "            summary.skipped_embed += False",
    ),
]

BOUNDARY = [
    (
        "gate.py",
        "カナリアの総合判定を常に合格にする",
        "    return GateReport(all(row[1] for row in rows), tuple(rows))",
        "    return GateReport(True, tuple(rows))",
    ),
    (
        "gate.py",
        "実行器をサンドボックス無しに差し替える",
        "    executor = SandboxExecutor(use_sandbox=True)",
        "    executor = SandboxExecutor(use_sandbox=False)",
    ),
    (
        "sandbox/canary.py",
        "空振り（ENOENT 等）も合格にする",
        "    if num in _BOUNDARY_ERRNOS:",
        "    if True:",
    ),
    (
        "sandbox/executor.py",
        "打ち切りの判定をマーカー判定より後ろに回す",
        "    if returncode in _KILL_RETURNCODES:",
        "    if False:",
    ),
    (
        "sandbox/executor.py",
        "タイムアウト後の 2 回目の communicate に上限を置かない",
        "                out, err = proc.communicate(timeout=_POST_KILL_DRAIN_SECONDS)",
        "                out, err = proc.communicate()",
    ),
    (
        "sandbox/executor.py",
        "回収できない子を exec_timeout でなく infra にする（採点されず毎回やり直しになる）",
        '                        verdict="exec_timeout",\n                        detail=(\n                            "タイムアウト',
        '                        verdict="infra",\n                        detail=(\n                            "タイムアウト',
    ),
    (
        "sandbox/executor.py",
        "子が終了済みでも結果ファイルを読まず exec_timeout に固定する（正解が 0 点でキャッシュに残る）",
        "                if proc.poll() is None:",
        "                if True:",
    ),
    (
        "sandbox/executor.py",
        "パイプが閉じない早期 return で走査していないことを記録しない",
        '                    workdir_scan="skipped",\n',
        "",
    ),
    (
        "sandbox/executor.py",
        "上限超過後にパイプを閉じない",
        "                        pipe.close()",
        "                        pass",
    ),
    (
        "sandbox/executor.py",
        "kill 時の ProcessLookupError を握らない（子が先に終了すると採点が中断する）",
        "            except ProcessLookupError:\n                # 直前に自分で終了していた",
        "            except ZeroDivisionError:\n                # 直前に自分で終了していた",
    ),
    # プロファイル版 2 の規則。対象は前後の改行まで含める — docstring に同じ規則名を
    # ``(deny signal)`` の形で書いており、改行が無いと先に現れる docstring 側を書き換える。
    (
        "sandbox/profile.py",
        "プロファイルで fork を拒否しない",
        "\n(deny process-fork)\n",
        "\n",
    ),
    (
        "sandbox/profile.py",
        "プロファイルで exec を拒否しない（Python 本体の再許可はそのまま）",
        "\n(deny process-exec*)\n",
        "\n",
    ),
    (
        "sandbox/profile.py",
        "プロファイルで他プロセスへのシグナルを拒否しない",
        "\n(deny signal)\n",
        "\n",
    ),
    (
        "sandbox/profile.py",
        "プロファイルで /dev を拒否しない",
        '\n(deny file-read* file-write* (subpath "/dev"))\n',
        "\n",
    ),
    (
        "sandbox/profile.py",
        "/dev で戻す範囲を /dev 全体に広げる",
        '(subpath "/dev/fd")',
        '(subpath "/dev")',
    ),
    (
        "sandbox/profile.py",
        "プロファイルで /Users の読み取りを拒否しない",
        '\n    (subpath "/Users")',
        "",
    ),
    (
        "sandbox/profile.py",
        "プロファイルで /Volumes の読み取りを拒否しない",
        '\n    (subpath "/Volumes")',
        "",
    ),
    (
        "sandbox/profile.py",
        "プロファイルで /private/tmp の読み取りを拒否しない",
        '\n    (subpath "/private/tmp")',
        "",
    ),
    (
        "sandbox/profile.py",
        "プロファイルで /private/var/tmp の読み取りを拒否しない",
        '\n    (subpath "/private/var/tmp")',
        "",
    ),
    (
        "sandbox/profile.py",
        "プロファイルで /private/var/folders の読み取りを拒否しない",
        '\n    (subpath "/private/var/folders"))',
        ")",
    ),
]

# --- Issue #26: 測っていない値や違う条件を結果に載せない
M += [
    (
        "report/render_gateaudit.py",
        "測れないケースでも数値列を出す",
        "        measured = case.measurable\n",
        "        measured = True\n",
    ),
    (
        "cli.py",
        "qb score: 1 件も採点しなくても記録済みの条件を上書きする",
        "        if summary.scored == 0:\n",
        "        if False:\n",
    ),
    (
        "cli.py",
        "qb score: 採点 0 件の回で、組がまだ丸ごと無いときも書かない",
        "            groups = [g for g in groups if not any(k in meta for k in g)]",
        "            groups = []",
    ),
    (
        "cli.py",
        "qb score: 採点 0 件の回で、組の一部だけ記録済みなら欠けた項目を補う",
        "if not any(k in meta for k in g)]",
        "if not all(k in meta for k in g)]",
    ),
    (
        "cli.py",
        "qb stability: 未実行のケースがあっても終了コードを 0 にする",
        "    return 1 if unrun else 0\n",
        "    return 0\n",
    ),
    (
        "cli.py",
        "qb stability: 未実行のケースを警告に出さない",
        "    unrun = _warn_unrun(result.unrun_cases)\n",
        "    unrun = False\n",
    ),
    (
        "cli.py",
        "未実行の警告が「あった」を返さない（qb report の終了コードが 0 になる）",
        "    return bool(unrun_cases)\n",
        "    return False\n",
    ),
    (
        "report/stability.py",
        "stability の結果に未実行のケースを載せない",
        "    result.unrun_cases = list(full.unrun_cases)\n",
        "",
    ),
]

# **kill されると finally は走らない。** 実際に背景実行を止めたときソースが
# 変異したまま残り、それを観測した。その瞬間に commit していれば、
# 安全策を無効化した状態が履歴に入っていた。番兵で次回に検出する。
SENTINEL = pathlib.Path(__file__).resolve().parent / ".mutate-in-progress"


def write_source(path: pathlib.Path, data: bytes) -> None:
    """ソースを書き、**そのファイルのバイトコードキャッシュを消す**。

    **これが無いと、変異が `.pyc` に残ったまま検査が続く。**

    Python は `.pyc` の有効性を「ソースの mtime（**秒**）とサイズ」で判定する。
    この道具は同じファイルを 1 秒以内に何度も書き換えるので、
    **バイト数の変わらない変異**（`a - b` を `b - a` にする類）を書いて戻すと、
    mtime もサイズも変異前と一致し、**変異したバイトコードが有効なまま残る**。

    実際に S6 で踏んだ。`ja_penalty` の符号を直したあとに変異検査を回したところ、
    ソースは正しいのにテストだけが失敗し続けた。`inspect.getsource` は
    ファイルを読むので正しく見え、**実行されているのは古いバイトコード**だった。

    影響は「実行後に手元が壊れる」だけではない。**検査の最中に、前の変異の
    バイトコードで次の変異を判定しうる** — 撃墜・生き残りの判定そのものが狂う。
    """
    path.write_bytes(data)
    cache = pathlib.Path(importlib.util.cache_from_source(str(path)))
    cache.unlink(missing_ok=True)


def main(argv: list[str]) -> int:
    """変異を 1 つずつ当てて pytest を回す。終了コードを返す。

    **モジュールの直下に置かない。** import しただけで検査が走り、ソースを
    書き換える。件数を数えるつもりの import でそれが起きた（#36）。
    """
    boundary_mode = "--boundary" in argv
    targets = BOUNDARY if boundary_mode else M
    pytest_args = BOUNDARY_ARGS if boundary_mode else FAST_ARGS
    print(f"対象: {'境界' if boundary_mode else '通常'}（{len(targets)} 変異）\n")

    if SENTINEL.exists():
        print(
            f"前回の実行が途中で止まっている: {SENTINEL.read_text().strip()}\n"
            f"そのファイルを git で戻してから {SENTINEL} を消すこと",
            file=sys.stderr,
        )
        return 2

    killed = survived = missing = 0
    for name, label, old, new in targets:
        path = ROOT / name
        backup = path.read_bytes()
        text = backup.decode()
        if old not in text:
            print(f"  ?? {label:48} 変異対象なし")
            missing += 1
            continue
        # **復元は finally に置く。** 例外や Ctrl-C で抜けると、変異したままの
        # ソースが手元に残る。検証のための道具が壊し得るのは本末転倒なので構造で塞ぐ。
        try:
            SENTINEL.write_text(f"{path}（{label}）\n")
            write_source(path, text.replace(old, new, 1).encode())
            rc = subprocess.run(
                [
                    "uv",
                    "run",
                    "pytest",
                    "-q",
                    "-x",
                    "--no-header",
                    "-p",
                    "no:cacheprovider",
                    *pytest_args,
                ],
                capture_output=True,
                text=True,
            ).returncode
        finally:
            write_source(path, backup)
            assert path.read_bytes() == backup, f"{path} の復元に失敗した"
            SENTINEL.unlink(missing_ok=True)
        if rc != 0:
            print(f"  ○ {label:48} 落ちた")
            killed += 1
        else:
            print(f"  ✗ {label:48} 生き残った")
            survived += 1

    print(f"\n殺した {killed} / 生き残り {survived} / 対象なし {missing}")
    return 1 if survived or missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

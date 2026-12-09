# 貢献について

**このプロジェクトは founder-maintained です。** ロードマップと採否は設立者が決めます。
そのうえで、**Issue は歓迎します。**

## Issue

次のものは歓迎します。

- バグ報告（**再現手順つき**だと直せる確率が上がります）
- 「こう使いたい」というユースケース
- ドキュメントの誤り・分かりにくさの指摘
- 機能要望

**機能要望は提案として扱い、実装を確約しません。** 出さない判断をすることもあります。
そのときは理由を書きます。

**レビュー・マージ・返信の期限は保証しません。** 個人が空き時間で回しています。

## セキュリティ

**脆弱性は public issue に書かないでください。**
[SECURITY.md](https://github.com/fracturelabdev/.github/blob/main/SECURITY.md) の経路でお願いします。

このリポジトリは**生成されたコードをローカルで実行します**（`code-gen` 次元）。
隔離の破れは、実害が出る種類の問題です。

## Pull Request

### 事前合意なしで受けるもの

- typo の修正
- ドキュメントの修正・追記（**ブランド資産に触れないもの**）
- テストの追加
- **再現手順の付いた局所的なバグ修正**

### 事前合意が要るもの（設計変更として扱います）

- 公開 API の変更
- 設定スキーマ・デフォルト値の変更
- **測る指標・ケースの条件の変更**
- **依存の追加**
- **隔離境界に触れる変更**（`sandbox/` とその呼び出し側）

**事前合意とは、Issue で ACK を得ることです。** ACK した Issue に紐づく PR だけ見ます。
先に大きな PR を書いても、こちらの都合で見られないことがあります。**先に Issue をください。**

### ケースを足すとき

**ケースの追加は「測る指標・ケースの条件の変更」に当たるので、先に Issue をください。**
そのうえで、次の 2 つを守ってください。

- **`task` を書く。** 同じ問題を日本語と英語で聞いても、独立した観測は 1 件です。
  `id` の数と観測の数は違うので、単位を明示してください。
  **対訳の対は同じ `task`** にします（`qb lint-cases` が検査します）
- **難度を先に測る。** 思いついた難度のまま書くと、全員解ける（ceiling）か
  誰も解けない（floor）になり、どちらも集計から外れます。
  候補を複数書いて 1 反復だけ回し、`qb report` の「識別力なし」に出たものを捨ててください

```sh
uv run qb run    --run probe --ids <候補の id> --repeats 1
uv run qb score  --run probe
uv run qb report --run probe
```

**この確認は 1 分で終わります。** やらずに本測定を回すと、
数百生成を費やしたあとで無駄だったと分かります（実際にやりました）。

### ブランド資産には触れないでください

**`assets/` がブランド資産です。** Organization の方針として、
ロゴ・ワードマーク・`brand/` 相当のファイルは MIT ではなく **All rights reserved** で、
リポジトリ直下の MIT の対象外です（`assets/LICENSE`）。
`assets/` の外にあるシンボルの複製（`site/favicon.svg`・`site/og.png`・`tools/og.svg`）も同じ扱いです。

**`assets/` に触れる PR は受けません。** 色の差し替え、比率の変更、回転、
要素の追加や削除、ロックアップの差し替えを含みます。
**原本は非公開の `organization-design/brand/` にあり、`assets/` はそのコピー**なので、
ここだけ直しても原本とずれるだけです。

## 投稿にあたって

PR や Issue を出すことで、次に同意したものとします。

- **投稿が自作であるか、投稿する権限を持っていること**
- **投稿が MIT ライセンスで提供されること**

そして、**次を含めないでください。**

- NDA の対象となる情報
- 勤務先のコード・顧客データ・実測値
- 秘密情報、第三者の非公開情報

**これは投稿者側にだけ課している規律ではありません。** このプロジェクトは公開前に
禁止語スキャンと git 履歴の確認を自分に課していますが、**外部からの混入は
自分のチェックリストでは防げない**ので、同じ規律を投稿者にも広げています。

## 手元で回す検査

PR を出す前にこれが通ることを確認してください。CI（`.github/workflows/checks.yml`）でも回ります。

```sh
uv sync --all-extras --dev
uv run ruff check src tests tools
uv run ruff format --check src tests tools
uv run mypy
uv run pytest -q --deselect tests/test_sandbox.py --cov=src/quirkbench --cov-report=term --cov-fail-under=90 --cov-config=.coveragerc-checks
uv run python tools/mutate.py
uv run python tools/check-workflow.py
uv run qb lint-cases
uv run python tools/check-readme.py
uv run python tools/check-site.py
uv run python tools/check-brand-license.py
git diff --exit-code -- src tools
uv run python tools/check-bytecode.py
```

**この一覧は CI と揃えてあります。** ずれていると、手元で通してから CI で落ちます。
`git diff --exit-code -- src tools` は変異検査のあとにソースが元どおりかを見るので、
`src/` と `tools/` に未コミットの変更があると手元では落ちます。コミットしてから回してください。
`tools/mutate.py --boundary`（隔離境界の変異）は macOS でしか回らないので、
`sandbox/` に触る PR は macOS で確認してください。

**CI の中だけで回るもの**（`checks` ジョブのワークフローに手順が直接書かれていて、一覧には入れていません）:

- **レポートが生成できること** — 合成した `runs/ci/generations.jsonl` に `qb score`・`qb report`・`qb stability` を回し、
  `report.md`・`compare.md`・`stability.md` が空でなく、「次元プロファイル」「独立な観測」と、
  0 をまたぐ印が出ることを確かめます
- **stub がテスト側に閉じていること** — `src/quirkbench/` が `tests` を import していないことを `grep` で確かめます
  （stub 実行器が本番の import 経路から届くと、サンドボックスを通さない実行ができてしまうため）

`tools/mutate.py` は**安全策を 1 つずつ無効化して、テストが落ちることを確かめます**。
**全部落ちるのが正常**です。生き残りが出たら、テストを足すか、そのガードが冗長なら消してください。

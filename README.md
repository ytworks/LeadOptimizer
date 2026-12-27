# LeadOptimizer

受容体 PDB、結合ポーズ付きの単一分子 SDF、制約 YAML の 3 ファイルから
低分子リードを探索する開発中の CLI です。[実装計画](docs/plans/2026-12-27-lead-optimization.md)
と [進捗](PROGRESS.md) を参照してください。

現時点で使えるコマンドは `leadopt schema` です。候補生成から GPU 計算までを
自動実行する `leadopt run` と公式イメージはまだ提供していません。

## YAML を検査する

リポジトリ直下で Python 3.12 と uv を使います。設定の検査には GPU は不要です。

```bash
uv sync --locked
.venv/bin/leadopt schema --json
.venv/bin/leadopt schema --config examples/leadopt.example.yaml --json
```

2 番目の CLI 呼び出しでは JSON Schema と既定値を補完した設定を返します。
未知キー、重複キー、不正な範囲や SMARTS は終了コード 2 で拒否します。
[設定例](examples/leadopt.example.yaml) の各上限は独立して変更できます。

| YAML キー | 既定値 | 対象 |
|---|---:|---|
| `search.max_generations` | 6 | 探索世代の上限 |
| `search.parents_per_generation` | 3 | 次世代の親数の上限。1〜3 件 |
| `search.max_children_per_lineage` | 2 | 同じ初代の子に由来する系列からの親数 |
| `generation.proposals_per_generation` | 30,000 | 全親・再生成を含む新規構造数 |
| `generation.proposals_per_parent` | 30,000 | 1 親の新規構造数 |
| `generation.max_attempts_per_parent` | 240,000 | 1 親の試行上限。重複や不適合も含む |
| `generation.resample_proposals_per_parent` | 128 | 昇格ゼロ時の追加生成用に親の配分内で確保する件数 |
| `docking.max_candidates_per_parent` | 128 | 全件ドッキングの 1 バッチの候補数。対照は別途 1 件 |
| `docking.shortlist_per_parent` | 12 | 各親の全バッチからマッピングに進める件数 |
| `rbfe.max_new_endpoints_per_generation` | 6 | 全親の新規終点数。初回 5 件と予備 1 件 |
| `rbfe.reserved_repair_edges_per_generation` | 2 | 補修・閉路・再検証の優先枠 |
| `budget.max_rbfe_edges_per_generation` | 8 | 1 世代の計算辺数 |
| `budget.max_rbfe_edges_total` | 48 | 全体の計算辺数 |
| `budget.max_docking_evaluations` | 200,000 | 全候補、対照、中間体、再試行を含む |

3 親で 30,000 件なら 1 親 10,000 件のうち 9,872 件を初回に割り当て、
128 件を再生成用に残します。小さい配分では予備枠を半分以下に抑えます。
`search.max_resamples_without_promotion: 0` で全枠を初回に回せます。
件数は上限です。生成可能な近傍が足りない場合や、対照と候補を予約できない場合は
目標未達のまま終了します。

## 世代別 CSV

[世代末処理](src/leadopt/generation.py) は、検証したポーズと FEP の記録を受け取り、
`generations/0001/` から順に次の UTF-8 CSV を書きます。0 件でもヘッダーを残します。

| ファイル | 行の範囲 |
|---|---|
| `all.csv` | 生成した全候補。ドッキング失敗や物性未達も保持 |
| `selected.csv` | 次世代の親に採用済み、または最新の最終候補。両方を満たす場合も 1 行 |
| `fep.csv` | 新たに FEP を実行した候補。失敗・保留も含み、過去の結果を再利用しただけの候補は除外 |

3 ファイルは同じ列を持ちます。立体込み SMILES、13 物性、各違反量、親・系列・ポーズ ID、
採用ポーズのドッキング得点、親比とシード比の ΔΔG・SE（kcal/mol）、品質状態を収録します。
測定できなかった数値は空欄とし、理由を `docking_reason` または `fep_reason` に記録します。
対照と仮想中間体は候補の一覧に含めません。

`selected` は `is_template` と `is_final` の論理和です。再評価時も親に採用した
履歴は維持し、最終候補フラグと比較値を更新します。`fep_executed` と `fep_reused`
で新規実行と再利用を区別します。ドッキング得点は昇格判定に使いません。

## 開発者向け検証

固定した [依存先](docker/dependencies.lock.json) のうち、CPU 試験には FastMapper の
ソースを使います。新しい作業用チェックアウトで次を実行します。

```bash
git clone https://github.com/ytworks/FastMapper.git .engines/FastMapper
git -C .engines/FastMapper checkout --detach 8aa244f228a5b3fa1554ddca71122afa368fbba2
PYTHONPATH=.engines/FastMapper/src .venv/bin/python -m pytest -q
```

CPU 試験には模擬した Uni-Dock2 の出力と cuFEP の準備データを含みます。
FastMapper 自体のマッピングと出力の再読込には実コードを使います。

実機用の試験は CUDA・cuPotential が使える環境で、固定した cuFEP と FastMapper、
`fastmapper-fep`、pytest を導入してから明示的に実行します。
TYK2 の 1 辺のネイティブ準備と両脚の短い動作確認までで止まります。

```bash
LEADOPT_TEST_NATIVE_TYK2=1 LEADOPT_CUFEP_SOURCE="$PWD/../cuFEP" \
RDK_USE_LEGACY_STEREO_PERCEPTION=1 python -m pytest -q tests/integration/test_native_tyk2.py
```

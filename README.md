# LeadOptimizer

受容体 PDB、結合ポーズ付きの単一分子 SDF、制約 YAML の 3 ファイルから
低分子リードを探索する開発中の CLI です。[実装計画](docs/plans/2026-12-27-lead-optimization.md)
と [結合試験・依存の版](docs/engine-contracts.md)、[進捗](PROGRESS.md) を参照してください。

## GPU で 1 世代を実行する

Linux/amd64 の NVIDIA GPU 機で、リポジトリの [Dockerfile](docker/Dockerfile)
から作業用イメージをビルドします。ビルドには Git と Docker BuildKit、依存先への
ネットワーク接続が必要です。`leadopt:dev-gpu` はローカルタグです。レジストリへの
[公式リリースの検査と配布手順](docs/release.md)を用意しています。

```bash
scripts/build-docker.sh
mkdir -p input results
cp examples/leadopt.smoke.yaml input/constraints.yaml
```

`input/target.pdb` と同じ座標系にある中性の単一分子を `input/seed.sdf` に
置きます。[小規模設定](examples/leadopt.smoke.yaml) は 8 GPU、最大 12 候補、
1 世代、RBFE 最大 1 辺です。複合体と溶媒の両脚で本番設定の計算が走ります。
GPU を使わず入力検査と小規模な生成だけを試す場合、下のコマンドから
`--gpus all` を外して末尾に `--dry-run` を付け、別の出力先を指定してください。

```bash
docker run --rm --init --stop-timeout 210 --network=none --gpus all --shm-size=16g \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/input:/input:ro" -v "$PWD/results:/results" \
  leadopt:dev-gpu run --protein /input/target.pdb --ligand /input/seed.sdf \
  --config /input/constraints.yaml --out /results/run01 --json
```

標準出力に JSON 1 件、進捗は標準エラーと `events.jsonl`、各ツールの出力は
`logs/` に記録します。終了コードは正常 0、実行障害 1、入力・環境不備 2、
一部未解決または中断 3 です。最終候補ゼロも正常終了し得ます。
設定 v2 では、まず `summary.json` と `recommended.csv`・`recommended.sdf` で
探索中に得た上位候補を確認できます。物性・構造条件とシード比の RBFE 改善条件を
すべて満たした候補は `final.csv`・`final.sdf` にまとめます。
中断後は同じ入力・設定・イメージ・出力先で `--resume` を付けます。
完了済みの実行では出力ハッシュを照合し、保存済みの結果を返します。

本計算が完了し、解析だけが残った場合は、終了コード 3 と
`pending_rbfe.stage="analysis"` が返ります。GPU 時間を使い切っていても、
実時間が残っているか上限がなければ、`--resume` で CPU 解析を回収できます。
`max_wall_hours: null` の場合、この回収に追加時間を指定しても警告だけで計上しません。
実時間を使い切った後で解析に 15 分追加する場合は、元のコマンドに
`--resume --analysis-extra-hours 0.25` を加えます。この延長で実行できるのは
[保存結果の照合、CPU 解析と出力](docs/runtime.md#中断後の計算と解析)だけです。

通常探索では `input/constraints.yaml` を [探索設定例](examples/leadopt.example.yaml)
に置き換えて新しい出力先で起動します。標準の生成器は `rdkit_local` です。
`flowr_root` と `hybrid` は [専用環境と重みを含めたビルド](docs/flowr.md) で使えます。
通常版で指定すると開始前の診断で停止します。
配置や結合の良否は予測であり、実測活性を示すものではありません。

## バイオアイソスターからも生成する

各世代の親を BioIsosterHopping で変換し、元の親と各変換体から同じ生成器で
候補を作れます。上の起動例で、YAML を次のファイルに置き換えます。

```bash
cp examples/leadopt.biohop.smoke.yaml input/constraints.yaml
```

この試験例は 1 世代、24 件、RBFE 最大 1 辺です。適格な変換体が 2 件以上あり、
全枠を使える場合、元の親から 12 件、変換体ごとに自身 1 件と追加生成 5 件を
評価します。変換体を増やしてもドッキングや計算の上限は変わりません。
[通常探索用の例](examples/leadopt.biohop.yaml) は全親で世代あたり最大 3 万件です。
既存の YAML では無効です。[設定項目](docs/settings.md#バイオアイソスターを起点とする生成)
で標準 239 方向への MMP 追加、逆変換、生成配分、起点数を変更できます。

固定骨格を指定すると変換時と追加生成時の両方で保持します。指定がなければ導入した
部分を再編集できます。元の親から大きく離れた変換体も生成起点に使えます。
変換体自身と追加生成物を評価するときは、元の親に対して類似度・重原子数差を検査し、
事前フィルターを通過した分子だけをドッキングします。ドッキングの参照ポーズと
親比の RBFE の比較対象は、すべての枝で世代開始時の親です。

BioHop で立体が未確定の変換体は既定で除外します。
`biohop.enumerate_new_stereocenters: true` にすると、固定部の外に新しくできた
四面体中心が 1～2 個の場合に限り、最大 4 種の異性体を個別に検査します。

直接変換の原子対応が合わない場合は、不一致の辺を外し、検証済みの計算、
ドッキング済みの候補、FastMapper が提案する仮想中間体の順で代替経路を探します。
`mapping.intermediates: "off"` でも既存の候補を経由できます。
準備で一部の辺が失敗したときは、全辺が通過した経路の終点と必要な中継候補を
まとめて一度だけ再準備します。中継専用の候補が復旧時の評価枠に入ることはありません。
本計算に投入されなかった中継候補は、元の順位で通常の評価候補に残ります。
残枠で経路全体を計算できない場合は次順位に進みます。準備の失敗を解消できず
`fep_reason=preparation_rejected` が残った場合、実行全体は `partial` になります。
本計算の件数と品質検査の合格数は `summary.json` の `generations` に記録します。
[TYK2 の検証結果](docs/plans/2026-12-27-biohop.md#検証結果) も参照してください。

## シードの骨格を全世代で固定する

YAML の既存の `generation` に固定部分を指定します。次の例は TYK2 の
`ejm_31` でピリジン環を固定し、環の外側の置換を許可します。

```yaml
generation:
  fixed_core_smarts: "c1cccnc1"
  fixed_seed_heavy_atom_indices: []
  max_fixed_core_rmsd_A: 0.50
```

同梱の試験用 SDF の先頭分子では、`fixed_core_smarts: null` と
`fixed_seed_heavy_atom_indices: [5, 3, 15, 14, 13, 6]` でも同じ環を指定できます。
番号はシードの通常の水素を除いた後の 0 始まりです。両方式の併用、複数箇所に
一致する SMARTS、非連結の指定は実行前に拒否します。
Uni-Dock2 が抽出できない部分芳香環（この例の `cnc` など）も入力エラーになります。
固定部が対称な場合は、置換位置と立体配置を照合してから、受容体座標系で比較します。`--dry-run` の JSON の
`input_check.fixed_core` で選んだ原子番号を確認できます。

明示指定時は原子種・結合・立体化学を維持し、受容体座標系でシードからの
固定部 RMSD が上限を超えたポーズを除外します。上限は各世代でシードを基準に
適用します。連結した共通骨格の重原子数の下限は `docking.min_core_atoms` を
優先し、未指定なら明示固定部の重原子数を使います。両方とも未指定の場合は
親ごとに `max(6, ceil(親の重原子数 × 0.5))` を使います。下限不足や判定の
時間切れはドッキングを計上する前に除外します。

## RDKit で生成する近傍

`rdkit-local/2` は、小官能基、環、リンカー付きの環、鎖状置換を交互に試します。
非環単結合から切り離せる末端環は、固定部を含まず、除去する原子が親の重原子の
半数未満なら、置換や短縮の対象です。親との重原子数差と類似度の条件は共通です。
環内やリンカーの局所編集には `generation.local_scaffold_hop_fraction` を使います。

既定では Br の付加や、四置換炭素の規則に必ず該当するリンカーの組合せを
列挙から外します。シードに有効な除外条件が当てはまる場合は警告を返し、
探索を継続します。同じ乱数シードでも生成順が変わるため、旧版の実行を
新しいバージョンの `--resume` で引き継ぐことはできません。

## ドッキング前に候補を絞る

`predock_filter` は既定で有効です。RDKit、FLOWR.ROOT、混合生成と再生成に
共通の条件を適用します。仮想中間体も検査し、親対照はそのまま残します。
大きな環、局所電荷、不安定な小員環、四置換炭素、イミン、構造アラート、
橋頭部と硫黄の結合状態を調べます。[各条件の説明](docs/settings.md#ドッキング前の除外条件)
と [全設定例](examples/leadopt.example.yaml) を参照してください。

分子量 200 Da 未満と PAINS 一致も除外する場合は、既存の設定欄を次のように編集します。

```yaml
predock_filter:
  enabled: true
  minimums: {mw: 200}
  exclude_pains: true
```

通常の `properties.final` や `target` から外れただけでは除外しません。
事前除外を無効にする場合は `predock_filter.enabled: false` を設定します。
RDKit 生成では `--dry-run` の `preview.csv` で事前に理由を確認できます。

## YAML を検査する

[全項目の既定値・単位・許容範囲](docs/settings.md) は製品と同じスキーマから生成し、
CI で設定例と照合します。設定の追加後は `.venv/bin/python scripts/config_reference.py`
で表を再生成できます。

リポジトリ直下で Python 3.12 と uv を使います。設定の検査には GPU は不要です。

```bash
uv sync --locked
.venv/bin/leadopt schema --json
.venv/bin/leadopt schema --config examples/leadopt.example.yaml --json
```

2 番目の CLI 呼び出しでは JSON Schema と既定値を補完した設定を返します。
未知キー、重複キー、不正な範囲や SMARTS は終了コード 2 で拒否します。
[設定例](examples/leadopt.example.yaml) は `schema_version: 2` を明示します。
既存の YAML で版が未指定、または `schema_version: 1` の場合は、親比の改善を必須とする
選抜と固定の FEP 枠を維持します。v1 の既定は最大 3 親、毎世代 6 終点・8 辺、合計 48 辺です。
v2 に移行するときは、以前の数値上限を残すか、親数に応じて増やしたい項目を
`auto` に変更するかを決め、新しい出力先を指定してください。

### v2 の主な上限

| YAML キー | 既定値 | 対象 |
|---|---:|---|
| `search.max_generations` | 6 | 探索世代の上限 |
| `search.stop_after_stale_generations` | 6 | 初適合後、最終候補の改善を待つ世代数 |
| `search.parents_per_generation` | 10 | 次世代の親数の上限 |
| `search.max_children_per_lineage` | 2 | 同じ初代の子に由来する系列からの親数 |
| `search.recommended_count` | 10 | 全世代を通じて推薦する構造数の上限 |
| `generation.proposals_per_generation` | 30,000 | 全親・再生成を含む新規構造数 |
| `generation.proposals_per_parent` | 30,000 | 1 親の新規構造数 |
| `generation.max_attempts_per_parent` | 240,000 | 1 親の試行上限。重複や不適合も含む |
| `generation.resample_proposals_per_parent` | 128 | 改善を確認できない場合の追加生成用に各親の配分内で確保する件数 |
| `docking.max_candidates_per_parent` | 128 | 1 バッチの候補上限。1 件以上通過したときだけ対照を追加 |
| `docking.shortlist_per_parent` | 12 | 各親の全バッチからマッピングに進める件数 |
| `rbfe.initial_endpoints` / `rbfe.initial_edges` | 6 / 8 | 初代の新規評価候補数（終点）と計算辺数 |
| `rbfe.endpoints_per_parent` / `rbfe.edges_per_parent` | 2 / 3 | 第 2 世代以降に実際の親数を掛ける終点数と辺数 |
| `rbfe.max_new_endpoints_per_generation` | `auto` | 数値で指定すると全親の終点数をさらに制限 |
| `rbfe.reserved_repair_edges_per_generation` | `auto` | 補修・閉路・再検証の優先枠。既定はその世代の辺数枠と終点枠の差 |
| `budget.max_rbfe_edges_per_generation` | `auto` | 数値で指定すると各世代の辺数をさらに制限 |
| `budget.max_rbfe_edges_total` | `auto` | 全世代の辺数上限。既定の 6 世代で最大 158 辺 |
| `budget.max_docking_evaluations` | 200,000 | 全候補、対照、中間体、再試行を含む |

10 親で 30,000 件なら 1 親 3,000 件のうち 2,872 件を初回に割り当て、
128 件を再生成用に残します。小さい配分では予備枠を半分以下に抑えます。
`search.max_resamples_without_promotion: 0` で全枠を初回に回せます。
件数は上限です。生成可能な近傍が足りない場合や、対照と候補を予約できない場合は
目標未達のまま終了します。

第 2 世代以降に実際の親が 4 件なら最大 8 終点・12 辺、10 件なら最大 20 終点・30 辺です。
5 世代で毎回 10 親に到達すると最大 `8 + 4 × 30 = 128` 辺です。
たとえば `budget.max_rbfe_edges_total: 48` を残せば、全世代の計算は最大 48 辺です。
[世代枠と予備枠の計算](docs/runtime.md#世代ごとの-fep-予算)も参照してください。

最終適合が初めて出た世代から、最良候補のシード比に保守幅を加えた値を記録します。
前回の記録から `search.min_best_gain_kcal_mol`（既定 0.20 kcal/mol）以上改善すると、
記録を更新して停滞数を 0 に戻します。物性未達の系列だけが伸びた世代や、再評価で
最終適合が消えた世代も停滞に数えます。v2 の既定では 6 世代の探索を停滞だけで
打ち切ることはありません。目標達成、予算到達、候補枯渇による終了は有効です。
版省略と v1 の既定は 2 世代です。どの版でも YAML で指定した値を優先します。

## 計算候補と次世代の親を選ぶ

マッピング候補を親ごとに 1 件に絞る場合は、親内の最上位を維持します。
2 件以上選べる場合は、対照よりドッキング得点の良い物性未達候補があれば 1 枠を確保します。

v2 では有効な親対照と検査済みの 3D ポーズがある候補から、次世代の親を上限まで選びます。
マッピング候補に入らなかった分子や物性未達の分子も対象です。対照、事前除外、ポーズ不合格、
中継専用の分子は選びません。親比の改善が 0 件でも探索を続けられます。

まず生成親との ΔΔG で次の区分を決めます。親がシードのネットワークに未接続で、
子のシード比が品質検査を通っている場合は、シード比で区分を決めます。
親比が得られる場合は、親比がほぼ 0 でも区分判定に親比を使います。

| 選ぶ順番 | `selection_reason` | 採用時に使った比較 |
|---|---|---|
| 1 | `rbfe_favorable` | 品質検査を通った ΔΔG が負。誤差を考慮すると改善を確定できない場合も含む |
| 2 | `docking_rank` | 未評価、品質保留、未接続、または ΔΔG がほぼ 0 |
| 3 | `rbfe_unfavorable` | 品質検査を通った ΔΔG が正 |

改善方向と悪化方向の各区分内では、全候補の結合順位を同じシードに対する
`ΔΔG(シード→候補) + k × SE(シード→候補)` で決めます。SE はネットワークの
共分散を使って求めます。改善方向の候補があれば、この値が最小の候補を最初に選びます。
他の枠では同じ区分内で未選択の系列を優先し、結合の指標、物性、構造多様性を
等しく順位に反映します。比較保留などの場合、同じバッチで測った親対照の得点を
候補の得点から引き、各親内での `docking_score − control_score` の相対順位を使います。
物性は final と target の
違反量の順位を平均し、多様性は選択済み分子との最大類似度で評価します。
同順位は構造 ID、ポーズ ID の順で解決します。初代の子ごとに系列が分かれ、
同系列の親数、親間の類似度、重複構造の制限によって採用数が上限を下回ることがあります。

例えばシード比 −2.50 の親から、親比 +0.15、シード比 −2.35 kcal/mol の子が
できた場合、親選抜では悪化方向に入り、ドッキング区分の後に評価します。物性を
満たすようになったこの子は、親に選ばれなくても全世代推薦と最終採用の対象になります。

全世代の推薦では初期シード比で同じ 3 区分を作り、系列数の制限を外して再選抜します。
`recommended.csv` の `rank` と `recommendation_reason` が最新の推薦順位と根拠です。
FEP 未評価の分子は採用したドッキング座標を、評価した終点は検証済みの RBFE 入力座標を
`recommended.sdf` に保存します。`summary.json` の `n_recommended` と `best_recommended`
で推薦を、`n_final` と `best` で厳格な最終条件を満たした候補を確認できます。
たとえば推薦が 10 件あっても、最終適合が 0 件なら `best` は `null` です。

## 世代別 CSV

[世代末処理](src/leadopt/generation.py) は、検証したポーズと FEP の記録を受け取り、
`generations/0001/` から順に次の UTF-8 CSV を書きます。0 件でもヘッダーを残します。

| ファイル | 行の範囲 |
|---|---|
| `all.csv` | 生成した全候補。事前除外、ドッキング失敗、物性未達も保持 |
| `selected.csv` | 次世代の親に採用済み、または最新の最終候補。両方を満たす場合も 1 行 |
| `fep.csv` | 新たに FEP を実行した候補。失敗・保留も含み、過去の結果を再利用しただけの候補は除外 |

3 ファイルは同じ列を持ちます。立体込み SMILES、13 物性、各違反量、親・系列・ポーズ ID、
採用ポーズのドッキング得点、親比とシード比の ΔΔG・SE（kcal/mol）、品質状態を収録します。
`predock_filtered=1` はドッキング前の除外です。`filter_reasons` に該当条件を
JSON 配列で残し、ドッキング得点と FEP の計算値は空欄とします。
除外した分子は生成件数に含め、ドッキングと FEP の予算には計上しません。
再生成を含めた世代の全件が除外された場合は `all_filtered` で正常終了します。
`docking_poses` は入力との対応を照合できた全ポーズの番号、SDF レコード番号、
得点、棄却理由を JSON 配列で保持します。`raw_best_docking_score` は検査前の最低値です。
`docking_score` は検査を通ったポーズの最低値で、全ポーズ棄却時は空欄です。
測定できなかった数値は空欄とし、理由を `docking_reason` または `fep_reason` に記録します。
対照と仮想中間体は候補の一覧に含めません。
生成候補の `fep_role` は評価終点なら `endpoint`、中継だけなら
`intermediate_only` です。後者はその位置までの計算 ID と品質を表示し、
次世代の親・推薦・最終候補の対象から外します。`direct_mapping_reason` は直接辺の棄却理由、
`mapping_rescued=1` は代替経路で親比を品質検査まで確認できたことを示します。
改善の判定は別に行います。原子の対応差と計画経路は `mapping_diagnostics.jsonl`
で確認できます。
`generator`、`edit_site`、`generation_attempt` は生成元、変更部位、試行番号、
`fep_path` は仮想中間体を含む経路です。v2 では、候補を生成した親を
`parent_pose_id`、新たに計算する経路の起点を `fep_origin` に残します。
親がシードと未接続なら、シードや接続済みのポーズから子を評価できます。
この場合に親比を計算できなければ、親比の欄は空欄にします。
重複のため新しい枠を使わなかった構造の由来は `lineage.json` の `other_origins` で追えます。

BioHop 有効時は同じ世代の `generation_seeds.csv` に元の親と変換体の一覧を残します。
未使用・除外の理由、変換規則と部位、物性、配分数、生成数、ドッキング・FEP・親採用の
件数を確認できます。`generation_seed_id` で世代別の 3 表と照合でき、
`is_biohop_product` で変換体そのものと追加生成物を区別できます。

RDKit の環・リンカー置換で親との類似度が不足した試行や、FLOWR.ROOT の
重原子数差・類似度・保持部分の検査で外れた試行は、該当時だけ
`outside_neighborhood.csv`（再生成時は `outside_neighborhood_resample.csv`）
に分けて記録します。親、試行番号、変更部位、SMILES、棄却理由、類似度を保存し、
ドッキングと FEP の予算は使いません。

`summary.json` の `generations` で生成数、検査通過数、FEP 終点数、新規計算辺数、
QC 合格辺数、採用数を確認できます。`direct_edge_difference_vs_all` は生成全件に
各 1 辺を使うと仮定した件数から、実際に計上した辺数を引いた参考値です。
全件で直接変換が成立する保証はなく、実行時間の節約量も表しません。

`selected` は `is_template` と `is_final` の論理和です。推薦だけでは 1 になりません。
v2 の `selection_rank` は親に採用した時点の 1 始まりの順位です。
以下の欄は採用時の記録です。後続世代でネットワークが変わっても維持します。

| 欄 | 読み方 |
|---|---|
| `selection_evidence_origin` | 区分を決めた比較元。`parent`、`seed`、`docking` のいずれか |
| `selection_ddg`、`selection_se` | 区分に用いた ΔΔG と SE。ドッキング区分では空欄 |
| `promotion_ddg_vs_parent`、`promotion_se_vs_parent` | 当時の生成親比。親が未接続なら空欄 |
| `selection_seed_ddg`、`selection_seed_se` | 当時のシード比。比較できた場合に保存 |
| `selection_seed_bound_kcal_mol` | 結合順位に使ったシード比の ΔΔG + k × SE。ドッキング区分では空欄 |
| `parent_improvement_confirmed` | 生成親比が改善条件を満たすと 1。従来の `rbfe_improvement_confirmed` と同じ値 |
| `seed_improvement_confirmed` | シード比が改善条件を満たすと 1。物性条件は別に判定 |

両方の改善確認には品質検査と `ΔΔG + k × SE < −min_gain` を使います。改善幅は
親比とシード比で個別に設定できます。例えば親が未接続でシード比が −3.0 ± 0.1 kcal/mol
なら、既定設定で親比の改善確認は 0、シード比の改善確認は 1 です。親に選ばれなかった
候補は上表の数値と比較元が空欄、確認フラグは 0 です。最新の判定には `ddg_vs_seed`、
`se_vs_seed` と、物性や構造の条件も含めた `is_final` を参照してください。

`fep_executed` と `fep_reused` で新規実行と再利用を区別します。
`fep_reason` の `not_shortlisted` は親内での絞り込みで落ちた候補、
`shortlisted_not_run` は絞り込みを通過し、予算枠などにより未実行の候補です。
最新のネットワークで親比の改善条件と最終条件を満たさない理由は
`promotion_failures` と `final_failures` に分かれます。

## 開発者向け検証

[GPU 時間と進捗の読み方](docs/runtime.md)、[GPU 配分の比較](docs/gpu-benchmarks.md) と
[中間体の受け渡し試験](docs/engine-contracts.md#受け渡しの再現試験) は
通常運用の外で明示的に実行します。

CPU 試験には [固定した依存先](docker/dependencies.lock.json) のうち、ankyra、
FastMapper、BioIsosterHopping のソースを使います。新しいチェックアウトで
Python 3.12 と uv を用意し、リポジトリ直下で次を実行します。

```bash
uv sync --locked
git clone https://github.com/ytworks/ankyra.git .engines/ankyra
git -C .engines/ankyra checkout --detach e0348fca188e142d584fa483067e52cdf0c78f33
git clone https://github.com/ytworks/FastMapper.git .engines/FastMapper
git -C .engines/FastMapper checkout --detach 8aa244f228a5b3fa1554ddca71122afa368fbba2
git clone https://github.com/ytworks/BioIsosterHopping.git .engines/BioIsosterHopping
git -C .engines/BioIsosterHopping checkout --detach 090a0ba2aac4fd64eddb711875aa22141a00845c
(
  export PYTHONPATH=.engines/FastMapper/src:.engines/BioIsosterHopping/src
  RDK_USE_LEGACY_STEREO_PERCEPTION=0 .venv/bin/python -m pytest -q &&
  RDK_USE_LEGACY_STEREO_PERCEPTION=1 .venv/bin/python -m pytest -q
)
```

CPU 試験には模擬した Uni-Dock2 の出力と cuFEP の準備データを含みます。
BioIsosterHopping の変換、FastMapper のマッピングと出力の再読込には実コードを使います。
公式 Docker では [ビルドスクリプト](scripts/build-docker.sh) が固定版を取得します。
実行時に追加のリポジトリや規則ファイルを渡す必要はありません。

実機用の試験は CUDA・cuPotential が使える環境で、固定した cuFEP と FastMapper、
`fastmapper-fep`、pytest を導入してから明示的に実行します。
TYK2 の 1 辺のネイティブ準備と両脚の短い動作確認までで止まります。

```bash
LEADOPT_TEST_NATIVE_TYK2=1 LEADOPT_CUFEP_SOURCE="$PWD/../cuFEP" \
RDK_USE_LEGACY_STEREO_PERCEPTION=1 python -m pytest -q tests/integration/test_native_tyk2.py
```

Docker から実計算と解析までを確認する試験では、固定した TYK2 データの
先頭 1 分子から実験値を除いて使います。新たに生成した分子で 1 辺を実行し、
両脚のバックエンド、解決済み設定、CSV、解析結果とハッシュを照合します。

```bash
LEADOPT_TEST_GPU_RUN=1 LEADOPT_GPU_IMAGE=leadopt:dev-gpu \
LEADOPT_CUFEP_SOURCE="$PWD/../cuFEP" \
  .venv/bin/python -m pytest -q tests/integration/test_gpu_run.py
```

### 実機結果の再生用イメージ

製品イメージには pytest が含まれません。保存結果の再生と中間体の試験には、
検査対象のイメージと同じ版のリポジトリから[試験専用のイメージ](docker/test/Dockerfile)
を一度ビルドします。別のタグで実行した場合は `BASE_IMAGE` にそのタグを指定します。
ビルド時にベースの `uv.lock` を使って試験用の依存を追加し、オフラインで試験します。
このイメージは配布や通常探索には使用しません。

```bash
docker build --platform linux/amd64 --build-arg BASE_IMAGE=leadopt:dev-gpu \
  -f docker/test/Dockerfile -t leadopt:test-gpu .
```

同じ設定で完了した 1 辺の TYK2 出力は、下記で読み取り専用の再検査ができます。
入力時のコンテナ内の絶対パスを保ってください。生成 ID と原子対応を照合し、
実際の出力 SDF と cuFEP の解析結果から世代別 CSV を再構成して比較します。
この試験はドッキングや MD を起動しません。

```bash
docker run --rm --pull=never --network=none --user "$(id -u):$(id -g)" \
  -v "$PWD/results:/results:ro" -e LEADOPT_REPLAY_TYK2=/results/run01 \
  leadopt:test-gpu tests/integration/test_replay.py
```

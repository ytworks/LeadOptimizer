# leadopt の YAML 設定

[設定例](../examples/leadopt.example.yaml) を編集して使用する。トップレベルは
1 個のマップとし、未知キー、重複キー、明示タグ、有限でない数値を受け付けない。
真偽値には `true` と `false` を使う。数値を文字列に変換しない。
省略した設定には既定値を使う。設定全体と機械可読のスキーマは
`leadopt schema --config /input/constraints.yaml --json` で照合できる。

## 探索の継続と FEP 予算

同梱例は `schema_version: 2`。旧 YAML（版の省略または `1`）は、親比の改善を
確認できたときだけ親を更新し、固定の FEP 予算を使う。旧設定から移行する際は
版を変更し、固定値で残したい上限以外は下記の `auto` を指定する。
旧 YAML では全世代の推薦を出力しない。`search.recommended_count` は省略または
既定値 10 のみ受け付ける。件数を変更する場合は `schema_version: 2` を指定する。
旧実行の再開には元の設定と同じソフトウェアを使う。

- `search.stop_after_stale_generations` は v2 で既定 6 世代、版省略と v1 では既定
  2 世代。明示した値を優先する。最終候補が初めて得られた世代から、シード比に保守幅を
  加えた最良値を記録する。前回の記録から `min_best_gain_kcal_mol` 以上改善すると
  記録を更新して停滞数を 0 に戻す。物性未達の親だけが改善しても停滞数は増える。
  既定の 6 世代は停滞だけでは途中終了しない。目標達成や予算などの終了条件は引き続き有効。
- `search.parents_per_generation` は各世代から選ぶ次の親の上限、`recommended_count`
  は全世代を通した推薦数の上限。各 10 件が既定。初代の子ごとに独立した系列を作り、
  その子孫から次の親に選ぶ数は 1 系列につき `max_children_per_lineage` 件まで（既定 2）。
  同一構造は重複採用しない。類似度上限や有効ポーズ数により枠が余ることがある。
- 次の親の区分判定は生成親比を優先し、親が未接続のときだけ品質検査済みのシード比を使う。
  ΔΔG が負、比較保留・未評価・差がほぼゼロ、ΔΔG が正の順に選ぶ。負と正の各区分の
  結合順位はシード比の `ΔΔG + uncertainty_multiplier × SE` が小さいほど高い。
  中央の区分では同じ親・世代内のドッキング対照差の順位を使う。
  全世代の推薦は常にシード比を使う。親比が求まらない場合はその欄を空にする。
  計算の起点は `fep_origin`、区分判定の比較元は `selection_evidence_origin` に記録する。
- 初代は `rbfe.initial_endpoints` 件、`rbfe.initial_edges` 辺。第 2 世代以降は
  その世代を開始した実親数に `endpoints_per_parent` と `edges_per_parent` をそれぞれ掛ける。
  既定で初代 6 件・8 辺、以後は 4 親なら 8 件・12 辺、10 親なら 20 件・30 辺。
- `rbfe.max_new_endpoints_per_generation` と `budget.max_rbfe_edges_per_generation`
  の整数は自動配分をさらに制限する。`budget.max_rbfe_edges_total: auto` は
  初代と残世代の最大親数で計算した辺数の合計（既定の 6 世代で 158 辺、5 世代で 128 辺）。
  明示した総上限とその残りを常に優先する。中間体、再検証、独立再計算も全て計上する。
- `rbfe.reserved_repair_edges_per_generation: auto` は辺数と終点枠の差を補修に優先配分する。
  再生成が有効で全親の一次枠を確保できる場合だけ 1 終点・1 辺を取り置く。
  区分判定の比較元に対する改善を確認できたら次点へ、確認できなければ再生成に回す。
  どちらも初回と閉路検証の後に残った終点・辺を使う。再開時にも同じ世代枠を守る。

## Boltz-2 を使う FEP 候補の選別

通常探索の設定例は `schema_version: 2` で `boltz2.enabled: true` とする。節を省略した
既存の YAML と従来の小規模試験例では無効。設定 v1 では有効化できない。

- 同じ親について全バッチの有効ポーズを集める。親対照との差、物性、構造の多様性で
  `boltz2.candidates_per_parent` 件まで選ぶ。初回と再生成の各回で既定は 24 件。
- `boltz2.msa_database_dir` にコンテナ内のローカル配列 DB の絶対パスを指定する。
  同一受容体の MSA は世代をまたいで共有する。`resources.boltz2_gpu_limit` の
  既定は 1 枚、通常探索の設定例では 8 枚。割り当てる GPU 数は `gpu_count` 以下とする。
- 親ごとに予測親和性の値が小さい順に `docking.shortlist_per_parent` 件までを
  マッピングに渡す。同点では一次選別の順を使う。この上限は一次選別件数以下とし、
  既定は 12 件。実際の FEP 終点数と辺数は世代・全体の残予算によって決まる。
- Boltz-2 の結果は FEP の優先順位に使う。FEP へは検査済みのドッキング座標を渡す。
  予測対象外の分子も探索の親と推薦に残せる。改善の確認には引き続き RBFE を使う。

## 項目間の条件

- `properties` を省略すると全既定値を使う。マップを明示した場合は書いた物性だけを
  判定に使い、空のマップで物性制限を解除する。どの場合も全 13 物性を出力する。
  正味電荷 0 はエンジンの前提条件として残る。
- 各物性には `final`、`target`、`scale`、`weight` の全てが必要。区間は両端を含む
  数値 2 個の配列で、下限 ≤ 上限とし、無制限の側は `null` にする。target は final の
  部分区間。個数・本数と電荷は整数。cLogP と電荷以外の境界は非負。
  scale は同じ単位の正の実数、weight は単位のない正の実数。
- 物性はプロトン化状態を維持し、通常の明示水素を除いた分子で評価する。丸め前の
  値から、範囲内は 0、外は最も近い境界までの距離を scale で割る。重み付き平均を
  final と target で別に求める。欠測と 1 項目でも違反のある結果は最終不合格。
  PAINS の `exclude_final` と必須 SMARTS は最終候補だけに適用する。
  禁止 SMARTS は新規候補と仮想中間体に適用する。
- `proposals_per_parent` は `max_attempts_per_parent` 以下。再生成は同じ世代と親の
  残枠を使う。ドッキングのバッチ件数に親対照は含めず、全体予算には含める。
  複数の親には同じ全体上限を適用し、各親の予算を加算して超過させない。
- 固定部には連結した SMARTS の一意な一致か、シードの通常の水素を除いた
  重原子の 0 始まりの重複しない連結番号列を使う。併用不可。空なら自動。
  各軸の箱は初期重原子の範囲の中点を中心に、最小辺長と幅＋両側余白の大きい方。
  全世代で同じ箱を使い、外に出たポーズは採用しない。
- `docking.min_core_atoms` で連結した共通骨格の重原子数の下限を指定する。
  `null` で固定部を明示したときは固定部の重原子数、未指定のときは参照重原子の
  半数の切上げと 6 の大きい方を使う。数値を指定しても明示固定部の保持は必須。
  ドッキングの計上前に共通骨格を検査し、不足や時間切れを記録する。
  `max_pose_transfer_rmsd_A` は採用ポーズと FastMapper の出力間の全重原子 RMSD
  上限。座標の重ね合わせは行わず、各座標の差も SDF 保存精度（0.000051 Å）
  以内とする。上限を大きくしても再配置は許可しない。
- GPU の工程別上限は `gpu_count` 以下。FLOWR.ROOT の生成枠は 1 枚以上とし、
  fragment_growing では親との重原子数差の上限を 1 以上とする。
  時間の `null` は上限なし。補修辺の優先枠は世代の辺数以下で、使わなければ解放する。
- 負の ΔΔG は結合に有利な予測。親比の改善確認と最終候補のシード比改善確認には、いずれも
  `ΔΔG + uncertainty_multiplier × SE < −min_gain` が必要。
  終了目標は最終候補のシード比に同じ保守幅を加えた値で判定する。
  マッピングの `min_improvement` は変換品質の改善幅を指定する。

## バイオアイソスターを起点とする生成

`biohop.enabled: true` で、各世代の各親に BioIsosterHopping の規則を 1 回適用する。
標準は 239 方向。`extended` で MMP 由来の規則を追加すると 266 方向、
`reverse` のみで逆方向を加えると 474 方向、両方を有効にすると 528 方向になる。
各変換体自身と、変換体から現行の生成器で作った候補を、元の親からの候補と合わせて評価する。
比較親とドッキングの対照は毎回その世代の元の親とする。

- `template_fraction` は親の生成枠のうち元の親から直接生成する割合。既定では半分。
  変換体が増えても世代、親、再生成の上限は増えない。
- `enumerate_new_stereocenters` の既定値は `false`。立体未確定の変換体は
  `undefined_stereo` で除外する。`true` では未確定の箇所が固定部外に新設された
  四面体中心 1～2 個だけの場合に限り、立体異性体を最大 4 件列挙する。
  各異性体を個別に検査し、生成枠と試行枠を共有する。親の既存の立体指定は維持する。
- `max_seeds_per_parent` は元の親を除いて展開する変換体の上限。`null` は件数を
  制限せず、利用可能な枠の範囲で適格な変換体を使う。
  初回は変換体自身と追加生成物に原則 1 件ずつ確保できる数まで起点を選び、
  余りを含め均等に配る。共通骨格の下限を満たす起点を優先し、変換部位と構造の
  多様性も考慮する。下限未達でも追加生成で条件を満たせるため起点として残す。
  再生成は同じ親の選択済み起点を再利用し、初回未選択なら新たに起点を選ぶ。
  同じ変換体自身は重ねて投入しない。
  適格な変換体がなければ元の親に配る。
- `num_conformers` は FLOWR.ROOT に渡す変換体の 3D 配置で試す配座数。
  `rdkit_local` では分子グラフを使う。いずれも明示固定部を維持する。

[通常の設定例](../examples/leadopt.biohop.yaml) と
[24 候補・最大 1 辺の試験例](../examples/leadopt.biohop.smoke.yaml) を用意している。

## ドッキング前の除外条件

`predock_filter.enabled` の既定値は `true`。以下の有効な判定のうち一つでも
一致すれば、その分子はドッキング、変換設計、親への昇格、最終候補から外れる。
全件が除外されても条件は緩和しない。シードは該当理由を警告し、シードと親対照は除外しない。
仮想中間体はドッキング予約前に判定し、除外理由はイベントに残す。

| キー | 除外条件 |
|---|---|
| `max_ring_size` | RDKit の環を構成する原子数が上限を超える。既定は 8 員環以上を除外 |
| `charged` | 反対符号の隣接原子がない −1 の原子、またはその条件で暗黙の水素を持つ +1 の原子 |
| `unstable_rings` | 3・4 員環の原子間に二重・三重・芳香族結合がある |
| `quaternary` | 脂肪族炭素が C、N、O、S のいずれか 4 原子と単結合する |
| `imine` | C=N 結合を含む |
| `unstable_structure` | ハロゲン、連続するヘテロ原子、多重結合、環の組合せなどの構造アラートに一致。Br を含む分子も該当 |
| `bredt_rule` | 環の共有経路の端点での多重結合・芳香族結合、孤立した不飽和の環接合部、指定した芳香環の橋かけ構造 |
| `sulfur_cation` | 形式電荷 +1 の各硫黄について、隣接原子を含む電荷合計が 0 以外の箇所が一つでもある |
| `max_bridgeheads` | RDKit の橋頭原子数が上限を超える。既定は 3 個以上を除外 |
| `unstable_sulfur` | ケクレ化し水素を付加したコピー上で、硫黄の電荷、結合種・本数、相手原子が許容条件から外れる |
| `exclude_pains` | RDKit の PAINS に一致。既定は無効。最終選抜時の `structural_filters.pains` と独立 |
| `minimums` | 指定した 13 物性のいずれかが個別の下限未満または非有限。既定は空。例は `{mw: 200, qed: 0.45}` |

二つの上限の無効化には `null` を使う。重複して一致する条件は全て記録する。
例えば C=N は `imine` と `unstable_structure` の両方に該当し得る。
アミナールなどを検出する 2 規則の中央炭素は飽和炭素に限定し、ウレアやカーバメートのカルボニル炭素には適用しない。
構造アラートは探索範囲を絞るための規則であり、実測した安定性や毒性を示すものではない。
`enabled: false` にしても、使用可能な元素、正味電荷 0、固定部分、禁止 SMARTS など
生成時の基本条件は引き続き適用される。

D は [rdMolDescriptors](https://www.rdkit.org/docs/source/rdkit.Chem.rdMolDescriptors.html)
を示す。関数の詳細は [Descriptors](https://www.rdkit.org/docs/source/rdkit.Chem.Descriptors.html)、
[Crippen](https://www.rdkit.org/docs/source/rdkit.Chem.Crippen.html)、
[QED](https://www.rdkit.org/docs/source/rdkit.Chem.QED.html) を参照。

<!-- tables generated by scripts/config_reference.py -->

## 設定キーと既定値

| キー | 型・範囲 | 単位 | 既定値 |
|---|---|---|---|
| `schema_version` | 整数 ≥1 ≤2 | 整数 | `2` |
| `seed` | 整数 ≥0 ≤2147483647 | 整数 | `42` |
| `search.max_generations` | 整数 >0 | 世代 | `6` |
| `search.parents_per_generation` | 整数 >0 | 件 | `10` |
| `search.max_children_per_lineage` | 整数 >0 | 件 | `2` |
| `search.recommended_count` | 整数 >0 | 件 | `10` |
| `search.max_resamples_without_promotion` | 整数 ≥0 ≤1 | 件 | `1` |
| `search.stop_after_stale_generations` | 整数 >0 | 世代 | `6` |
| `search.min_best_gain_kcal_mol` | 実数 ≥0 | kcal/mol | `0.2` |
| `search.target_vs_seed_kcal_mol` | 実数 ≤0 / null | kcal/mol | `null` |
| `generation.provider` | "rdkit_local" / "flowr_root" / "hybrid" | — | `"rdkit_local"` |
| `generation.flowr_mode` | "substructure_inpainting" / "scaffold_elaboration" / "fragment_growing" / "scaffold_hopping" | — | `"substructure_inpainting"` |
| `generation.flowr_batch_size` | 整数 ≥1 ≤1024 | 件 | `128` |
| `generation.hybrid_flowr_fraction` | 実数 >0 <1 | 無次元 | `0.5` |
| `generation.proposals_per_generation` | 整数 >0 | 件 | `30000` |
| `generation.proposals_per_parent` | 整数 >0 | 件 | `30000` |
| `generation.max_attempts_per_parent` | 整数 >0 | 件 | `240000` |
| `generation.resample_proposals_per_parent` | 整数 >0 | 件 | `128` |
| `generation.edit_sites_per_proposal` | 整数 ≥1 ≤1 | 件 | `1` |
| `generation.local_scaffold_hop_fraction` | 実数 ≥0 ≤1 | 無次元 | `0.1` |
| `generation.fixed_core_smarts` | 文字列 / null | — | `null` |
| `generation.fixed_seed_heavy_atom_indices` | 整数 ≥0 の配列 | 重原子番号 | `[]` |
| `generation.max_fixed_core_rmsd_A` | 実数 ≥0 | Å | `0.5` |
| `generation.max_heavy_atom_delta_from_parent` | 整数 ≥0 | 重原子 | `5` |
| `generation.min_parent_tanimoto` | 実数 ≥0 ≤1 | 無次元 | `0.45` |
| `generation.max_tanimoto_between_templates` | 実数 ≥0 ≤1 | 無次元 | `0.85` |
| `biohop.enabled` | 真偽値 | — | `false` |
| `biohop.extended` | 真偽値 | — | `false` |
| `biohop.reverse` | 真偽値 | — | `false` |
| `biohop.enumerate_new_stereocenters` | 真偽値 | — | `false` |
| `biohop.template_fraction` | 実数 ≥0 ≤1 | 無次元 | `0.5` |
| `biohop.max_seeds_per_parent` | 整数 >0 / null | 件 | `null` |
| `biohop.num_conformers` | 整数 ≥1 ≤64 | 件 | `4` |
| `structural_filters.forbidden_smarts` | 文字列 の配列 | — | `[]` |
| `structural_filters.required_final_smarts` | 文字列 の配列 | — | `[]` |
| `structural_filters.pains` | "report" / "exclude_final" / "off" | — | `"report"` |
| `predock_filter.enabled` | 真偽値 | — | `true` |
| `predock_filter.max_ring_size` | 整数 ≥3 / null | 原子 | `7` |
| `predock_filter.charged` | 真偽値 | — | `true` |
| `predock_filter.unstable_rings` | 真偽値 | — | `true` |
| `predock_filter.quaternary` | 真偽値 | — | `true` |
| `predock_filter.imine` | 真偽値 | — | `true` |
| `predock_filter.unstable_structure` | 真偽値 | — | `true` |
| `predock_filter.bredt_rule` | 真偽値 | — | `true` |
| `predock_filter.sulfur_cation` | 真偽値 | — | `true` |
| `predock_filter.max_bridgeheads` | 整数 ≥0 / null | 原子 | `2` |
| `predock_filter.unstable_sulfur` | 真偽値 | — | `true` |
| `predock_filter.exclude_pains` | 真偽値 | — | `false` |
| `predock_filter.minimums` | 物性名から下限値（実数）へのマップ | 各物性と同じ | `{}` |
| `docking.engine` | "unidock2" | — | `"unidock2"` |
| `docking.box_padding_per_side_A` | 実数 ≥0 | Å | `5.0` |
| `docking.min_box_edge_A` | 実数 >0 | Å | `20.0` |
| `docking.max_candidates_per_parent` | 整数 >0 | 件 | `128` |
| `docking.shortlist_per_parent` | 整数 >0 | 件 | `12` |
| `docking.min_core_atoms` | 整数 >0 / null | 重原子 | `null` |
| `docking.max_pose_transfer_rmsd_A` | 実数 ≥0 | Å | `1.0` |
| `docking.max_parent_core_rmsd_A` | 実数 ≥0 | Å | `1.0` |
| `boltz2.enabled` | 真偽値 | — | `false` |
| `boltz2.candidates_per_parent` | 整数 >0 | 件 | `24` |
| `boltz2.msa_database_dir` | 文字列 | — | `"/data/colabfold"` |
| `mapping.backend` | "cpu" | — | `"cpu"` |
| `mapping.intermediates` | "off" / "bridge" / "auto" | — | `"auto"` |
| `mapping.max_intermediates_per_path` | 整数 ≥1 ≤2 | 件 | `2` |
| `mapping.hard_quality` | 実数 ≥0 ≤1 | 無次元 | `0.45` |
| `mapping.min_improvement` | 実数 >0 ≤1 | 無次元 | `0.1` |
| `rbfe.protocol` | "cufep_rbfe_defaults" | — | `"cufep_rbfe_defaults"` |
| `rbfe.require_reliable` | true | — | `true` |
| `rbfe.require_sufficient_samples` | 真偽値 | — | `true` |
| `rbfe.cycle_z_max` | 実数 >0 | SE 倍 | `3.0` |
| `rbfe.uncertainty_multiplier` | 実数 ≥0 | SE 倍 | `1.0` |
| `rbfe.min_gain_vs_parent_kcal_mol` | 実数 ≥0 | kcal/mol | `0.0` |
| `rbfe.min_gain_vs_seed_kcal_mol` | 実数 ≥0 | kcal/mol | `0.0` |
| `rbfe.initial_endpoints` | 整数 >0 | 件 | `6` |
| `rbfe.initial_edges` | 整数 >0 | 辺 | `8` |
| `rbfe.endpoints_per_parent` | 整数 >0 | 件 | `2` |
| `rbfe.edges_per_parent` | 整数 >0 | 辺 | `3` |
| `rbfe.max_new_endpoints_per_generation` | 整数 >0 / "auto" | 件 | `"auto"` |
| `rbfe.reserved_repair_edges_per_generation` | 整数 ≥0 / "auto" | 辺 | `"auto"` |
| `budget.max_docking_evaluations` | 整数 >0 | 件 | `200000` |
| `budget.max_rbfe_edges_per_generation` | 整数 >0 / "auto" | 辺 | `"auto"` |
| `budget.max_rbfe_edges_total` | 整数 >0 / "auto" | 辺 | `"auto"` |
| `budget.max_gpu_hours` | 実数 >0 / null | 時間 | `null` |
| `budget.max_wall_hours` | 実数 >0 / null | 時間 | `null` |
| `budget.max_transient_retries` | 整数 ≥0 | 件 | `1` |
| `resources.gpu_count` | 整数 >0 | 枚 | `8` |
| `resources.scheduling` | "stage_exclusive" | — | `"stage_exclusive"` |
| `resources.generation_gpu_limit` | 整数 ≥0 | 枚 | `1` |
| `resources.docking_gpu_limit` | 整数 >0 | 枚 | `2` |
| `resources.boltz2_gpu_limit` | 整数 >0 | 枚 | `1` |
| `resources.rbfe_gpu_limit` | 整数 >0 | 枚 | `8` |
| `resources.cpu_workers` | "auto" / 整数 ≥1 ≤1024 | 件 | `"auto"` |

## properties の既定値

| キー | RDKit 関数 | 単位・範囲 | final | target | scale | weight |
|---|---|---|---|---|---|---|
| `mw` | `Descriptors.MolWt` | Da | `[180, 450]` | `[250, 400]` | 50.0 | 1.0 |
| `clogp` | `Crippen.MolLogP` | 無次元 | `[0.0, 4.5]` | `[1.0, 3.5]` | 1.0 | 1.5 |
| `tpsa` | `D.CalcTPSA` | Å² | `[30, 120]` | `[45, 95]` | 20.0 | 1.0 |
| `hbd` | `D.CalcNumHBD` | 個 | `[0, 3]` | `[0, 2]` | 1.0 | 0.5 |
| `hba` | `D.CalcNumHBA` | 個 | `[0, 9]` | `[2, 7]` | 2.0 | 0.5 |
| `rotatable_bonds` | `D.CalcNumRotatableBonds (Strict)` | 本 | `[0, 8]` | `[0, 6]` | 2.0 | 1.0 |
| `rings` | `D.CalcNumRings` | 個 | `[1, 5]` | `[2, 4]` | 1.0 | 0.5 |
| `aromatic_rings` | `D.CalcNumAromaticRings` | 個 | `[0, 3]` | `[0, 2]` | 1.0 | 0.5 |
| `fraction_csp3` | `D.CalcFractionCSP3` | 0〜1 | `[0.15, 1.0]` | `[0.25, 1.0]` | 0.15 | 0.5 |
| `qed` | `QED.qed` | 0〜1 | `[0.45, 1.0]` | `[0.65, 1.0]` | 0.15 | 0.5 |
| `formal_charge` | `Chem.GetFormalCharge` | e | `[0, 0]` | `[0, 0]` | 1.0 | 1.0 |
| `heavy_atoms` | `D.CalcNumHeavyAtoms` | 個 | `[12, 34]` | `[17, 30]` | 5.0 | 0.5 |
| `stereocenters` | `D.CalcNumAtomStereoCenters` | 個 | `[0, 4]` | `[0, 2]` | 1.0 | 0.5 |

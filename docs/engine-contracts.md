# leadopt の結合試験と版の固定

2026-12-27 に各リポジトリの main を再確認した。調査時と比較して ankyra、
FastMapper、cuFEP の各 HEAD に差分はなかった。下記の組合せで検査する。
各リポジトリへの変更は不要。イメージ内で Uni-Dock2 の SDF 読み込み部分に
下記の修正を適用する。固定値は [ロックファイル](../docker/dependencies.lock.json)
で確認できる。

| 依存先 | 採用コミット | 再利用する実装 | leadopt が責任を持つ処理 |
|---|---|---|---|
| [BioIsosterHopping](https://github.com/ytworks/BioIsosterHopping/tree/090a0ba2aac4fd64eddb711875aa22141a00845c) | `090a0ba2aac4fd64eddb711875aa22141a00845c` | `catalog.Catalog.validate`、`generate.select`、`chemistry.compile_reaction` と `checked_product` | 反応前後の重原子対応、固定部、変換規則と出典、生成シードの適格性を確認 |
| [ankyra](https://github.com/ytworks/ankyra/tree/e0348fca188e142d584fa483067e52cdf0c78f33) | `e0348fca188e142d584fa483067e52cdf0c78f33` | `prep.template.filter_by_common_core`、`prep.ligand.write_sdf_files`、`engines.unidock2.build_config` | 準備後の原子順、親対照、固定部、共有 SDF の各ポーズと得点を照合 |
| [FastMapper](https://github.com/ytworks/FastMapper/tree/8aa244f228a5b3fa1554ddca71122afa368fbba2) | `8aa244f228a5b3fa1554ddca71122afa368fbba2` | `planner._assess`、`intermediates.suggest/choose`、`output.export`、`fep.load_bundle`、`fastmapper-fep prepare` | 位置決め済みの重原子ビューを与え、実行する経路と補修辺を限定。失敗した束の一部分をそのまま起動しない |
| [cuFEP](https://github.com/ytworks/cuFEP/tree/d2fe912b2a01f69135640e07753b3e1c7ebd88b8) | `d2fe912b2a01f69135640e07753b3e1c7ebd88b8` | `prep.protein.prepare_protein`、`rbfe.prep.prepared_edge`、`cufep rbfe run`、生成された `analyze.sh` | 準備済みの両脚を照合し、暗黙の代替を禁止。各辺の品質を検査して世代をまたぐ推定を再計算 |
| [FLOWR.ROOT](https://github.com/jule-c/flowr_root/tree/739a33c2aab74d074dd24605b9a2e34dc809ae9c) | `739a33c2aab74d074dd24605b9a2e34dc809ae9c` | `flowr.scriptutil.load_model`、`flowr.gen.utils.load_data_from_pdb`、`flowr.gen.generate.generate_ligands_per_target` | [推論環境](flowr.md)、重みの検証、変更原子、出力の再検査、混合生成 |
| [Boltz-2](https://github.com/jwohlwend/boltz/tree/v2.2.1) | [2.2.1](../docker/boltz2/boltz.lock) | `boltz predict` | [構造と親和性の予測](boltz2.md)、固定した重みと分子辞書、各候補の結果と順位 |
| [ColabFold](https://github.com/sokrypton/ColabFold) | [1.6.3](../docker/boltz2/msa.lock) + [MMseqs2 18-8cc5c](https://github.com/soedinglab/MMseqs2/releases/tag/18-8cc5c) | `colabfold_search` | UniRef30 と環境配列 DB、受容体配列と MSA の一致、再開時の照合 |

## どのイメージで何を確認したか

以下は Linux/amd64 で確認したローカルのイメージ ID。公開レジストリの取得先や
再ビルド時の同一ダイジェストを保証する値としては扱わない。

| 対象 | SHA-256 | 確認範囲 |
|---|---|---|
| [4038bba の Boltz-2 専用イメージ](plans/2026-12-28-boltz2-screening.md) | `2859f191e9860315bc2301e8e069efff4130efe8a8dc0d2cead938896a7592fc` | TYK2 のローカル MSA、8 GPU で 24 件の評価、上位 12 件から RBFE 1 辺の両脚・解析と完了後の再開 |
| ankyra GPU ベース | `276b1b295179a96cc494d8a6c634ea96306e29d41d42f9c801454952d7a85400` | Dockerfile 内で固定した取得用 digest |
| cuFEP ベース（初回） | `0579bc22a694190c936bd93a2fa21a9bd29122bd5bd0b46f5538a48b8275570e` | ビルドスクリプトで CUDA と micromamba の版を固定したローカルビルド |
| cuFEP ベース（再ビルド） | `ac633629b6797367e42811d49689993836ac795d6b1f053762268f9c913eebed` | `e1a9de0` のビルド時に記録したローカル ID |
| `7d534e5d34d2775e5a604741e5e42e5fcd2e82b9` | `d205ca63b825dedab42649e1b56019842902ee854c6540c21e56cbe4a4d291ca` | 指定 SHA の上流 cuFEP Dockerfile から組み合わせた 3 入力の GPU 実行 |
| `e1a9de0f282fcb1f8265c5e3144534062bf12bf8` | `366a7f156b18f830184e937ce34c5b5aed1f29c11dfe562685543a04d7059d69` | 公式ビルドスクリプト、CPU 契約試験、ドライランと再開、既存ポーズと計算入力の再照合 |
| `198fc9797d95f8e41d48d9bbb05df79941c1232d` | `1a7ae862b8fdf278becf56f9d0c83552c9cc63b60ee098950194f8d1bde36420` | SDF 修正後の実ファイル確認、二世代再生、並列 CSV、SBOM と通知文 |
| `d1dea1a7193275f536d5230deb485a50bfe57e00` | `8d87c31bb72ee8fd714f9a2c9c2d5f340f9f591d670243d132ed005b75361b15` | 閉路の再検査、コンテナの CPU 試験、二世代再生、3 入力でのドライランと再開 |
| `7bc98cb0d2c32c901f475ccc59d151504c6ad3d9` | `a61718791e82003aeae8696f4b8959d811fd76b06925ec66d2a46dfaa42ddee9` | レビュー修正後の 8 GPU 本計算・解析・再開 |
| `a64978164fa26369d07d2fc72b89b502b6d5fe26` | `ecb875d88a5406bd6f7dff981c9267871a766e4252f50ad17eaeab01fa32889e` | 非 root 用キャッシュの修正後に再ビルド。保存結果の再開と再生を検証 |
| `4bee5cdb9f470df5b69782ab6699de15fc6adc02` | `d698aebe2d7cc8dd5899938f8ca71f55a4a11e4bd88e5efa3eff92c0e9e2318e` | 保存した 6 ポーズと仮想中間体で 7 辺のネイティブ準備・両脚・解析 |
| `09805ab6b921c47f25b7fa001b3c431e08244f9f` | `c8bff26b74d07037e76539e572673198eae20536d4c63479aa84d891dc0652aa` | 再計画、入力ハッシュと計算後の全候補列の再照合 |
| `9d853210e1c968d549824ad166a0e49697706256` | `e282f8f98d048d2d08f8a69dec5d6973a800a489a0a99b431ad7172ea0001509` | 再計画・解析再開の修正後に保存済み 7 辺を再生して照合 |
| `e2f86e55f48732b5a62d912da5e76535605fe653` | `df0be1b79469dd56a70e864fd24314d2601129471f0e26d5b241d0cc8ada0262` | [v2 の 5 世代試験](plans/2026-12-28-continuous-search.md)。8 GPU で 2 辺の両脚を実行し推薦・親更新・再開を確認 |

BioIsosterHopping を含む生成・物性評価は RDKit 2026.09.3、ankyra は RDKit 2026.09.2、
FastMapper のネイティブ準備と cuFEP は RDKit 2026.03.1、OpenMM 8.6.1。
別々の Python で実行する。版をまたいで SDF の出力順や化学構造の一致を仮定しない。
ダウンロードした依存の利用条件は配布前に個別に確認する。[cuFEP の案内](https://github.com/ytworks/cuFEP/blob/d2fe912b2a01f69135640e07753b3e1c7ebd88b8/docs/LICENSING.md)
とイメージ内の `/licenses` を参照。レジストリ公開は行っていない。

## バイオアイソスター変換の確認

BioHop を有効にすると、[変換処理](../src/leadopt/chemistry/biohop.py) が
`biohop` パッケージの Python ソースと同梱のデータ CSV を照合する。
ファイルごとの相対パスと SHA-256 から求めたハッシュは、ロックの `sha256.biohop` と
一致する必要がある。複数の反応経路から同じ構造が得られても、規則 ID、出典 ID、
親の置換部位、残った原子の対応を経路ごとに残す。番号は通常の水素を除いた後の
0 始まりで、対応の順序は変換体、元の親とする。

RDKit での生成は分子グラフを使う。[FLOWR.ROOT](flowr.md) に渡す変換体は
`fastmapper.pose.generate_poses` で生成用の座標を作る。ドッキングと FEP では
元の親を比較基準とし、生成に使った配座から結合改善を判定しない。

## 監査の順序

1. `inputs.json` の原本ハッシュ、`resolved.json`、`versions.json` と実行 ID を確認する。
   `environment.json` と `events.jsonl` で GPU UUID と子プロセス内の番号を対応させる。
2. `docking/<batch>/ankyra/` の候補 CSV、準備結果と、`batch-000000/poses.sdf` の
   元ファイル・分子添字・ポーズ番号を照合する。コア RMSD は受容体の座標系で測る。
   採用得点と検査前の最低得点には異なるポーズが対応し得る。
   `predock_filtered.excluded` は除外分子数で、`filter_reasons` は理由ごとの件数。
   同じ分子が複数の理由に該当すると後者の合計が大きくなる。
   `admitted` は共通骨格の検査前の通過数で、コア不足は別のイベントで確認する。
3. `networks/<job>/map/` の `leadopt-plan.json`、`pairs.csv` と
   `common/manifest.json` を突き合わせる。仮想中間体があれば `intermediates.csv`
   とも照合する。仮想中間体や閉路を追加しても比較親と新規終点の定義は変わらない。
4. `cufep/report.json` の採用辺、電荷、Kartograf 対応、両脚と成分を再検査し、
   `validated.json` の全ハッシュを検証する。FastMapper の
   `mapping.allow_partial_fused_rings=false` を保持し、`backend.fallback=none`
   だけを追記した別設定をネイティブローダーで読み直す。
5. 本計算は同じフォルダで `cufep rbfe run leadopt-strict.yaml --gpus …` を起動する。
   `run.sh` の既定の代替設定を避けるためこの起動方法を採る。割り当てと MPS は
   cuFEP が管理する。既定のチェックポイント間隔はシミュレーション時間で 250 ps。
   停止前に実時間で 195 秒の余裕を取る。強制停止時は最後の保存点以降の進捗を失い得る。
   `eta_scope=rbfe_sampling` は各脚の反復速度から見積もった同時サンプリングの残時間で、
   未着手の世代や解析時間を含まない。速度が不明な脚があれば推定は null になる。
6. `runs/0001/resolved_config.yaml`、両脚の `result.json`、`summary.json` の
   `edges` と解析後のハッシュを確認する。負の ΔΔG は終点が有利という予測を表す。
   重み付き最小二乗の SE は独立な辺誤差を仮定し、共通経路の共分散を含む。
   系統的な力場誤差や結合様式の誤りは含まない。閉路がない比較は `unchecked` とする。

## 大きな SDF での欠落を防ぐ

Uni-Dock2 0.6.3 のトポロジー準備では一度に複数の分子を中間 SDF に書く。
同梱 RDKit 2025.09.5 で `$$$$` の末尾がファイルの先頭からちょうど 65,536 バイトに
当たると、`list(Chem.SDMolSupplier(...))` の長さ取得後に次の分子が読めなかった。
3 万件試験で異なる 2 ファイルに発生し、同じ現象を 2 分子でも再現した。

[ビルド時の変更](../docker/patch_ud2_sdf.py) は当該箇所で順に読み込む。
変更前後のファイルの SHA-256 が固定値と異なる場合はビルドを中止する。
[境界試験](../docker/check_ud2_sdf.py) では実際の Uni-Dock2 の読み込み関数に
2 分子を渡し、順序と分子名を照合する。原子の扱い、構造の採否、探索条件は変更しない。
実際に失敗した 2 ファイルからも全 44 分子を読み取れた。
同一の 512 件で GPU を 1、2、4 枚とした場合、いずれも 506 件に生の得点があり、
同じ 293 件に有効なポーズが得られた。大規模な再試験は開発時間を優先し、
2 バッチ計 8,192 件の完了後に停止した。3 万件の完走や最適な GPU 枚数は未確認。

## TYK2 の実機確認

### レビュー修正後

[8 GPU 結合試験](plans/2026-12-27-reviewed-gpu-smoke.md) では `7bc98cb` から
公式スクリプトでビルドした GPU 版を使用した。外部通信を遮断し、
`examples/leadopt.smoke.yaml` と TYK2 の 2 構造ファイルで実行した。
実行 ID は `4e12ac60ac12430cbdeca27c3a9ea541`。

- 生成 12 件、事前除外 0 件、対照込み 13 評価。12 件のポーズが検査を通過した。
  新規終点と計算は各 1 件。全候補を直接変換する仮定と比べた差は 11 辺。
- 1 辺が両脚で cuPotential を使用。適応計算で両脚とも 12 窓となった。
  準備 150.1 秒、本計算 752.3 秒、解析 2.4 秒。8 枚の RTX PRO 6000 Blackwell
  Server Edition で全工程の実時間は約 16 分 22 秒、割当は 2.023 GPU 時間。
- QC 合格。シード比の予測 ΔΔG は −0.220 kcal/mol、SE は 0.064 kcal/mol。
  1 辺なので閉路検査は未実施。親の条件は通過し、FractionCSP3 が
  0.0714 と下限 0.15 に届かず最終候補は 0 件。実測活性は評価していない。
- 実行中の Matplotlib は書き込み先を一時ディレクトリに変更した。
  `a649781` はビルド時の root によるキャッシュ作成を実行時と分離した。
  両イメージで `versions.json` が一致し、再開時の JSON、イベント、台帳は不変。
  追加の MD は実行していない。TYK2 の末端 UNK と SEQRES の警告は残る。

### 初回の実機試験

3 入力と [小規模試験と同じ設定](../examples/leadopt.smoke.yaml) により
外部ネットワークを切った状態で `leadopt run` を実行した。シードは ejm_31。
タンパク質の SEQRES 対応に警告があり、構造だけでは残基の欠損を完全には否定できない。

- 候補 12 件と親対照 1 件をドッキングした。9 候補に採用可能なポーズがあり、
  残る 3 件は衝突で棄却した。全件に各 1 辺を仮定した場合との差は 11 辺。
- 選出した 1 辺は両脚で cuPotential を使用し、独立に適応させた結果は両脚とも
  12 窓。既定の平衡化と本計算の後、解析と出力まで終了コード 0 で完了した。
- 親比とシード比は同じ比較で、ΔΔG は −0.670 kcal/mol、推定 SE は 0.050 kcal/mol。
  1 辺のため閉路検証はできない。親の昇格条件を満たす一方、FractionCSP3 が
  下限 0.15 を下回るため最終候補は 0 件。実測活性の根拠にはならない。
- 同じイメージで `--resume` を実行し、標準出力の JSON がバイト単位で一致した。
  再ビルドしたイメージでは MD を追加せず、保存したポーズとエンジン結果から
  CSV の既存列の一致、全 12 件の生の得点、採用・実行フラグを確認した。

## 受け渡しの再現試験

[中間体の試験](../tests/integration/test_tyk2_bridge.py) は TYK2 の既知の 3D 座標を
試験用に再生する。ejm_46 と ejm_49 の変換に対し FastMapper が提案した構造に
ejm_31 があれば、そのポーズだけを返す。試験のマッピング改善量は 0.01 に指定し、
製品既定値 0.10 は変更しない。経路 2 辺を出力し、再読込時の ID と経路を検査する。
GPU 準備の実測では 2 辺が連結し、準備失敗と枝刈りはともに 0 件だった。
`validated.json` の検証後に予約の直前で停止し、MD と解析の起動がないことを
イベントでも検査した。準備時に `runs/0001/edges` は作成される。
対照や橋渡しの分子を自動で探索候補に加えない。次の試験で `--gpus` と
`LEADOPT_PREFLIGHT_BRIDGE` を省くと、CUDA を使わず変換設計まで実施する。
先に [再生用イメージ](../README.md#実機結果の再生用イメージ) をビルドする。

```bash
docker run --rm --init --pull=never --network=none --gpus device=0 --shm-size=16g \
  --user "$(id -u):$(id -g)" -v "$PWD/results:/results:ro" \
  -e LEADOPT_TYK2_RECEPTOR=/results/run01/receptor.pdb -e LEADOPT_PREFLIGHT_BRIDGE=1 \
  leadopt:test-gpu tests/integration/test_tyk2_bridge.py
```

[完了結果の再読込](../tests/integration/test_replay.py) は各世代 1 辺の TYK2 試験を対象に、
原本のハッシュ、各ポーズ、昇格後の親、準備の検証記録と解析のハッシュを照合する。
過去版の入力署名は保存当時の解決済み設定から再構成する。この検査で実行ディレクトリは
更新しない。製品の `--resume` はソースや設定が変わると再開を拒否する。

### 原子対応の確認と代替経路

[ネイティブの照合処理](../src/leadopt/adapters/_mapping_check.py) は
FastMapper の出力済み SDF を cuFEP 環境の別プロセスで読み、CPU で
Kartograf の対応と比較する。両者が違う場合に異元素対を削って通す処理は行わない。
棄却した辺は逆向きも除く。再開時は候補順、両端のポーズ、予算、
除外辺、設定、マニフェストと判定のハッシュを照合する。

- `mapping_diagnostics.jsonl` の `a` と `b` は元のポーズ ID。差分の `i`、`j` は
  対象バンドルの明示水素を含む SDF 順で 0 始まり。`source`、元素・同位体、
  受容体座標系での距離（Å）を保存する。棄却したバンドルと修復後の
  バンドルはそれぞれのマニフェストのハッシュで区別する。
- 直接辺が不適合でも既計算経路を優先し、次に同じ親の検査済みポーズを調べる。
  `off` は仮想中間体を生成しない。`bridge` は切れた経路を補い、
  `auto` は低品質の直接辺の置換も検討する。新しい中間体は事前フィルター、
  固定部、共通骨格、ドッキングとポーズ検査が必要。親対照もドッキング枠に含める。
- 経路の全辺と閉路を事前照合し、その後のネイティブ準備も省略しない。
  両脚の準備で初めて対応差が出た場合は、元の辺の一覧・向き・失敗内容を照合し、
  マッピングの既知の失敗だけを除いて新しいディレクトリで計画し直す。
  予算は MD 開始前にまとめて予約する。欠落、不明な実行エラー、
  変更されたマニフェストは化学的な不一致として処理しない。
- `direct_mapping_reason` が空欄でも、すべての直接辺を検査した保証はない。
  `mapping_rescued` は品質検査後に計算できた親比を表す。途中で弱くなった場合も
  経路全体で元の親と比較する。閉路のない比較には `unchecked` を付ける。

### 再計画と解析のみの再開

- 旧計画で予算不足だった候補を再配分するとき、すでに実行・再利用した候補は
  除く。準備で棄却された計画を組み直す場合、再投入する未実行候補の
  `fep_reason` は `shortlisted_not_run` に戻す。直接辺の不一致記録は保持する。
- 生成済みの候補を中継だけに使う場合も、採用ポーズとシードの固定部を
  準備前に照合する。中継として計上した場合だけ `fep_role=intermediate_only`
  を付ける。計画だけで破棄した中継は FEP 実行一覧に含めない。
- 先行ジョブに未予約の準備却下がある場合、起動・結果の記録がなく、
  準備報告の全辺とマニフェストを照合できた場合だけ、再準備せずに却下を再生する。
  GPU 予算を使い切っていても後続の解析待ちに到達できる。新たに MD を起動する場合の
  195 秒の余裕は引き続き必要。解析そのものには実時間の上限が適用される。

### 既計算の経路を延長する場合

生成元からの直接辺が成立しない場合、同じ実行で検証済みのシード連結成分と
同じ計画内で費用を計上済みの経路から既存ポーズを探す。過去のポーズを新しい参照に
するときは、そのポーズでポケットを切り出す。
`auto` では直接辺の品質が `hard_quality` 未満の場合にも、
`max(hard_quality, 直接辺の品質 + min_improvement)` 以上の新しい 1 辺を探し、
新しい中間体を必要とする経路より優先する。恒久的に棄却した候補は次の配分から除く。
配分不足で保留した経路は、その候補を調べた時点より使える辺数が増えたときだけ
再検討する。例えば親の配分が 2 辺で先頭候補が 1 辺を使うと、次の候補の残枠は
1 辺となる。再配分時に 2 辺あれば中間体を 1 個経由する経路を試せる。
先行経路が共有する無向辺は 1 回だけ数え、後続候補と後付けの閉路は
当時の残枠から引かない。再配分中も各親の計画直前に残枠を確認する。
親のポーズ、受容体、設定と中間体が同じなら、候補リストが変わってもドッキングを再利用する。
[既存経路の選択](../src/leadopt/adapters/history.py) では測定した ΔΔG の大小を使わない。
異なるプロトコル、品質不合格、閉路不整合、未連結の辺を経路に含めない。
座標、原子順、立体、プロトン化状態を再照合する。別実行の CSV は取り込まない。

### 不整合な閉路の再検査

全域木に 1 辺を追加して得られる基本閉路に加え、複数の基本閉路を組み合わせた
単純閉路を調べる。並行辺は計算 ID ごとに区別する。基本閉路の残差から求めた
z 値の上界が閾値未満なら追加列挙を省略できる。大量の閉路を含む密なネットワークでは
列挙に時間がかかる。基本閉路と追加検出した不整合を監査用に残す。

符号付きの閉路和の絶対値が合成 SE の `cycle_z_max` 倍を超えたら、その閉路の全辺を
推定と `qc_passed_edges` から除外する。後から辺が増えて基底となる閉路が変わっても、
すでに確認した不整合は解除しない。除外で比較が保留になった当世代の終点には、
補修用の残枠で未試行の独立な直接辺を最大 1 本ずつ検討する。
生成元の親を優先し、次にシードと連結した別のポーズをマッピング品質で選ぶ。
逆向きの既試行辺や隔離した辺を再利用しない。初回検査では次点または再生成用の
1 辺を保護し、その処理後は補修枠・世代上限・実行全体の残りを同時に確認する。
新しい 1 辺も両脚の準備、予約、品質判定を通し、終点は二重に計上しない。
`cycle_verification` イベントに元の経路と検証経路を記録する。比較親は変えない。
有効な経路を確保できなければ、当該比較は保留を続ける。

例えば、既にシードから P へ計算済みで P から C への直接辺が成立しないとき、
シードから C への新しい 1 辺だけで P と C がつながる場合がある。比較親は P を維持する。
`fep_path` は P、シード、C の順となる。`fep_reused_ids` に既存の計算 ID、
`fep_attempt_ids` に今回の新しい計算 ID を記録する。推定には全ての有効辺と共分散を使う。

## 二世代の実測と再現性

3 入力の Docker 試験を別ディレクトリで独立に実行した。小規模設定から
`search.max_generations` と `budget.max_rbfe_edges_total` を 2 に変えた。
各世代 12 件、対照各 1 件、RBFE は世代ごとに上限 1 辺とした。
事前指定した肩代わりの親や実験値は使っていない。

| 世代 | 得点を取得した候補 | ポーズ検査合格 | 生成元に対する ΔΔG ± SE（kcal/mol） | 昇格 | 最終 |
|---|---:|---:|---:|---:|---:|
| 1 | 12 | 9 | −0.482 ± 0.054 | 1 | 0 |
| 2 | 12 | 8 | +1.520 ± 0.143 | 0 | 0 |

各世代の 1 辺が両脚の QC に合格した。初代の親は FractionCSP3 が約 0.071 と
制約外でも、親比の改善を満たして昇格した。第 2 世代ではこの分子の検証済み
ポーズを参照して候補を生成した。計算対象のシード比は +1.037 ± 0.153 kcal/mol。
全世代に適合する最終候補はなく、上限 2 辺で正常終了した。全候補に直接 1 辺ずつ
使う仮定との差は 22 辺。両世代の 3 種類の CSV は実行記録から再現できた。

最初の単世代試験とこの二世代試験の第 1 辺は FastMapper の manifest の SHA-256 が
同じでも、推定値が異なった。両試験の値は混合せず、判断はそれぞれの実行内で行った。
SE は各実行内の推定誤差であり、独立実行間のばらつきの上限ではない。
いずれも閉路のないネットワークなので、閉路整合性は未検証。

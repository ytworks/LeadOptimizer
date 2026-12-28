# ドッキング後の Boltz-2 選別

## 最初の実行

[README の実行条件](../README.md) を満たす Linux GPU 機で、リポジトリのルートから起動します。
入力 PDB と同じ座標系にある 3D リガンドを SDF に 1 分子だけ入れます。

```bash
scripts/run-screening.sh input/target.pdb input/seed.sdf \
  examples/leadopt.boltz2.smoke.yaml results/boltz01
```

この例は 8 GPU、1 世代、RBFE 最大 1 辺です。通常の探索には
[leadopt.example.yaml](../examples/leadopt.example.yaml) と新しい出力先を指定します。
GPU が少ない場合は `resources.gpu_count` と各段階の GPU 上限を使用可能な枚数に合わせます。
`boltz2` 節を省略した既存 YAML は従来の選別を維持します。

1. ローカルに対応するイメージがなければ、基本 GPU イメージと Boltz-2 2.2.1、
   ColabFold 1.6.3、MMseqs2 18 の専用実行環境をビルドします。モデルと分子辞書の
   SHA-256 を照合します。
2. 配列 DB が未構築なら、専用 Docker ボリュームに UniRef30 2302 と分類情報、
   ColabFold 環境配列 DB 202108 を取得して展開します。取得量は約 237 GB です。
   初回の空き容量検査は DB 用に 940 GB を要求します。イメージと結果用の空きも
   確保してください。CPU での一括検索には [ColabFold の推奨構成](https://github.com/sokrypton/ColabFold#generating-msas-for-large-scale-structurecomplex-predictions)
   を参照してください。初回取得で中断した場合は同じコマンドで検査済み部分を再利用できます。
   通信の一時障害と HTTP 429・5xx は再試行します。取得や展開に失敗すると
   並行取得を中断し、展開が完了したアーカイブの一時ファイルを削除します。
3. セットアップ用コンテナには分子や出力をマウントしません。探索は常に
   `--network=none` で DB を読み取り専用にし、準備した受容体から配列と構造テンプレートを作ります。
   最初の評価時にローカルで MSA を計算し、同一実行の全候補、全世代で共有します。
   配列不一致や相同配列が見つからない場合は停止します。

| 環境変数 | 用途 |
|---|---|
| `LEADOPT_GPU_IMAGE` | 構築済みの専用イメージ名。指定すると自動ビルドを省略。既定はコミット別のタグ |
| `BASE_IMAGE` | 同じリビジョンで用意した基本イメージ。[FLOWR.ROOT と併用](flowr.md) するときにも使用 |
| `BOLTZ_CACHE` | ビルド時に `boltz2_conf.ckpt`、`boltz2_aff.ckpt`、`mols.tar` を取得済みのローカルディレクトリ |
| `LEADOPT_DB_VOLUME` | DB 専用の Docker ボリューム名。既定は `leadopt-colabfold-v1` |

DB は分類・マッピング、配列ヘッダーを含む36ファイルの有無とサイズを検査します。
旧形式の18件のマニフェストもそのまま読み取り、同じ36ファイルを検査します。
DB の版やファイルサイズが異なる場合は自動上書きせずに停止します。
新規構築するときは空の専用ボリューム名を指定してください。
コンテナ内の DB のマウント先には既定の `/data/colabfold` を推奨します。
作業領域の `/tmp` とその配下は使用できません。
同じイメージと構築済み DB があればオフラインで繰り返し実行できます。

### フル DB の実測例

TYK2 の単鎖受容体を 128 論理 CPU、メモリ約 1 TiB の Linux 機で検索したとき、
展開済み DB は約 521 GiB、MSA 生成は約 26 分 36 秒でした。環境配列 DB の検索で
MMseqs2 が表示したメモリ見積もりは `773G` でした。これは当該実行の検索条件での
見積もりです。実測ピークや最低要件は未確認です。別の出力先で新たに探索を始めると
DB は共用され、MSA は再計算されます。

## 選別と予算

- 同じ親の全ドッキングバッチから対照付きの有効ポーズを集め、構造を重複排除します。
  対照とのスコア差、物性、多様性を使い、`boltz2.candidates_per_parent` 件（標準 24 件）までを選びます。
- 受容体のテンプレート、MSA、各リガンドの立体化学付き SMILES から Boltz-2 で予測します。
  [予測値の定義](https://github.com/jwohlwend/boltz/blob/v2.2.1/docs/prediction.md#output)
  に従い、`affinity_pred_value`（IC50 を µM で表した値の常用対数）の小さい順で
  `docking.shortlist_per_parent` 件（標準 12 件）までをマッピング候補にします。同点では一次選別順を使います。
  予測値は類縁体の計算順を決める目安です。活性の実測値や RBFE の代用には使いません。
- FEP の出発座標には検査済みドッキングポーズを使います。接続可能な経路と残予算で実行件数が決まり、
  通常設定の終点は初代最大 6 件、以後は親あたり最大 2 件です。再生成分にも独立に
  24 件から 12 件への選別を適用し、同じ世代の残予算を使います。
- 次世代の親、推薦、改善や最終候補の判定には Boltz-2 の順位を直接使いません。
  FEP 未実行でも探索用の親や推薦に残る場合があります。

## 記録と再開

`generations/0001/all.csv` などで一次順位 `docking_rank`、予測値 `boltz2_affinity`、
二次順位 `boltz2_rank`、選外・失敗理由 `boltz2_reason` を照合できます。
`boltz2_probability`、`boltz2_ligand_iptm`、`boltz2_confidence` は参考値です。
FEP 実行の有無は `fep_executed` と `fep_reason` で確認します。
`summary.json` の世代別集計には `boltz2_candidates`、`boltz2_scored`、
`boltz2_failed`、`boltz2_shortlisted` が入ります。MSA と推論の時間は
`budget_used` に記録し、推論中に割り当てた GPU 時間も全体予算に含めます。

分子の標準化で構造が変わった候補は `boltz2_reason=standardization_changed` と
記録し、その候補の予測を再試行しません。一次順位は残し、予測値と二次順位は空欄にします。
出力の欠落や不正などの一時失敗は `budget.max_transient_retries` 回まで再試行します。

| その回の結果 | 次の処理 |
|---|---|
| 予測成功が1件以上 | 成功分だけを親ごとに順位付けして FEP 候補を決定 |
| 全件が標準化による棄却 | FEP は0件。残予算と探索設定に従って再生成・次世代へ自動継続 |
| 成功がなく一時失敗が残る | FEP の前で保留。再開時は未確定分だけを再試行 |

再開には同じイメージ、入力、設定、出力先を使い、コマンド末尾に `--resume` を加えます。
台帳に保存済みの予測を照合し、未確定分を再実行します。完了した MD の解析だけに
時間を追加する場合は [CPU 解析の再開](../README.md#結果の確認と再開) を参照してください。

## TYK2 の結合試験

専用イメージと DB の構築後に、[固定版の cuFEP](../docker/dependencies.lock.json)
のチェックアウトを使います。ホストの Python には pytest と PyYAML が必要です。

```bash
export LEADOPT_GPU_IMAGE="leadopt:screening-$(git rev-parse --short=12 HEAD)"
export LEADOPT_CUFEP_SOURCE=/path/to/cuFEP
export LEADOPT_BOLTZ_RESULT="$PWD/results/tyk2-test"
LEADOPT_TEST_BOLTZ_GPU=1 python3 -m pytest -q tests/integration/test_boltz_gpu.py
```

空の出力先に実行し、24 件の予測、上位 12 件から 1 辺の両脚と解析、
完了後の再開で出力と台帳が変わらないことを検査します。
`LEADOPT_BOLTZ_RESULT` だけを設定した場合は、保存済み結果を再検査します。

再生成の試験には、同じ専用イメージと入力元を指定した状態で次を実行します。
4 GPU で 2 世代を探索し、各世代の初回と再生成でそれぞれ 4 件を予測して
2 件を選びます。候補生成、ドッキング、MSA と推論を実行し、この試験だけは
マッピング計画の応答を「経路なし」に固定します。FEP に進めない場合にも
次世代の親を選べること、MSA 検索が 1 回で済むことを検査します。
実際のマッピングと MD は上の 1 辺の試験で確認します。

```bash
LEADOPT_TEST_BOLTZ_RESAMPLE=1 LEADOPT_RESAMPLE_RESULT="$PWD/results/tyk2-resample" \
  python3 -m pytest -q tests/integration/test_boltz_gpu.py -k resample
```

全件棄却の試験では、テスト用のワーカー起動時に分子同一性の判定だけを
「構造が変わった」に固定します。4 GPU の環境で MSA とドッキングを実行し、
2世代の初回と再生成で計16件を棄却します。予測と FEP に進まないこと、
再試行がないこと、完了後の再開で台帳と出力が変わらないことを確認します。

```bash
LEADOPT_TEST_BOLTZ_REJECTIONS=1 LEADOPT_REJECTIONS_RESULT="$PWD/results/tyk2-rejections" \
  python3 -m pytest -q tests/integration/test_boltz_gpu.py -k permanent
```

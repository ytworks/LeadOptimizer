# GPU 配分の比較

通常の `leadopt run` に組み込まず、同じビルドと入力を使う独立した試験にする。
コンテナ内の Python を使う。スクリプトはチェックアウトした同じコミットから
読み取り専用で渡し、出力には未使用のディレクトリを指定する。各コマンドは
`scripts/build-docker.sh` で作ったローカルイメージを想定する。計算ノードを
他の処理と共有する場合は、実行前に割り当てた GPU の空きを確認する。

## ドッキング

次の例は同一の親から最大 512 件を生成し、GPU 枚数を変えて順番に試す。
通常の受容体準備、対照と候補の予約、初回生成と再生成の割当、各ポーズの
照合、親内の選抜、世代別 CSV 出力を使う。マッピングと MD は起動しない。

```bash
docker run --rm --init --network none --gpus all --shm-size=16g \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/scripts:/bench:ro" -v "$PWD/input:/input:ro" -v "$PWD/results:/results" \
  --entrypoint /opt/leadopt/env/bin/python leadopt:dev-gpu \
  /bench/benchmark_docking.py --protein /input/target.pdb --ligand /input/seed.sdf \
  --config /opt/leadopt/examples/leadopt.example.yaml --out /results/docking-pilot \
  --gpu-counts 1 2 4 --proposals 512 --batch-size 512
```

開発中は `--gpu-counts 1` だけで最大 128 件を検査できる。YAML がこれより
小さい場合はその上限を使う。1 世代 3 万件の負荷試験を意図した場合だけ、
`--proposals 30000` と明示する。出力先も変更する。
`--proposals` は YAML の世代および親の上限以内に制限する。
各枚数ごとに独立した台帳を持ち、同じ試験を複数回
走らせれば総費用もその分増える。候補が枯渇したときは実数を記録する。

- 小バッチは 1 枚で処理し、大きなバッチでは準備済み 32 分子につき 1 枚を
  目安に GPU と CPU の設定上限まで分割する。これは初期設定で、実測による
  最適値ではない。各処理は固有の UUID と作業ディレクトリを使う。同じ
  バッチの対照を 1 回だけ計上し、受容体 DMS は実行単位でハッシュを確認する。
- `comparison.json` には目標数と生成数、実際の GPU 枚数、対照等を含む消費数、
  生スコア取得数、検査通過数、棄却理由、準備込み時間、GPU 割当時間を記録する。
  `generated` は事前除外も含む。`predock_filtered` は除外数、`filter_reasons`
  は条件別件数で、複数理由があると合計は除外数を上回る。`failures` と
  `rejected_fraction` の対象は通過した `docking_eligible` 件だけとする。
  全件除外時は比率を null とし、GPU 配分を比較できないためこの試験は終了コード 3 を返す。
  準備済み受容体、シード、順序付き候補が変わった場合は比較を拒否する。
  枚数による採否の変化と、両方で採用されたポーズのスコア差を分ける。
- `gpu-N/generations/0001/all.csv` に全候補の物性・スコア・棄却理由を残す。
  MD を行わないため `selected.csv` と `fep.csv` はヘッダーだけになる。
  枚数、生成数、スコア取得の確認が不足したときは終了コード 3 を返す。

### 計算済みバッチから CSV を検証する

完了した試験の `gpu-N` を読み取り専用で渡す。次の例では上記の 4 GPU の結果を
使用する。SQLite の台帳を作業先に複製し、生成を同じ順に再生してから
チェックポイントの得点とポーズを照合する。エンジンを呼び出そうとした場合や、
消費枠、候補順、3 表の SHA-256 のいずれかに差がある場合は失敗する。

```bash
docker run --rm --init --network=none --pull=never \
  --user "$(id -u):$(id -g)" -v "$PWD/tests:/checks/tests:ro" \
  -v "$PWD/results:/results:ro" -e LEADOPT_REPLAY_DOCKING=/results/docking-pilot/gpu-4 \
  --entrypoint /opt/leadopt/env/bin/python leadopt:dev-gpu \
  -m pytest -q -p no:cacheprovider /checks/tests/integration/test_docking_replay.py
```

## RBFE

この比較専用に準備した、未実行の独立したネットワークを入力にする。
`native.plan` が作成した作業先ごとに、固定ポーズの `map/leadopt-plan.json`、
共通入力、全辺の FastMapper ネイティブ準備を完了した
`map/cufep/validated.json` が必要になる。通常の 3 入力での探索には
比較用のデータを要求しない。完了済み実行を初期化して再利用しない。

下記は入力と費用上限の検査に限る。GPU に接続しない。
`--work` には各ジョブの `map` の親ディレクトリを並べる。

```bash
docker run --rm --init --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/scripts:/bench:ro" -v "$PWD/prepared:/prepared:ro" \
  -v "$PWD/results:/results" --entrypoint /opt/leadopt/env/bin/python leadopt:dev-gpu \
  /bench/benchmark_rbfe.py --config /opt/leadopt/examples/leadopt.example.yaml \
  --out /results/rbfe-plan --work /prepared/A /prepared/B /prepared/C /prepared/D
```

実際の比較を行う場合に限り、Docker オプションに
`--gpus all --shm-size=16g --stop-timeout 240` を指定して、新しい出力先に変更し、
スクリプト引数に `--execute` を加える。通常と同じ長さで適応サンプリングを行う。
1 回の呼び出しで実施できる各構成を順番に試すため、以下の計算量が発生する。

| 独立な準備済みネットワーク数 | 実施する配分 | 元の全辺数に対する MD 回数 |
| --- | --- | --- |
| 0 | 全件スキップ | 0 倍 |
| 1 | 8 枚で順次 | 1 倍 |
| 2〜3 | 8 枚で順次、4 枚 × 2 並列 | 2 倍 |
| 4 以上 | 8 枚で順次、4 枚 × 2 並列、2 枚 × 4 並列 | 3 倍 |

- 全構成分の辺数を合計して実行全体の上限と照合し、構成ごとの辺と終点も
  世代上限で検査する。独立数が不足した構成は理由を添えて省略する。
  受容体が同じ場合は、立体を含む化学構造を共有するネットワークを拒否する。
  既存の計算、途中の出力、重複ディレクトリ、リンクやハッシュ不一致も拒否する。
- 構成ごとに元入力の専用コピーを作り、全ファイルのハッシュとネイティブの
  読み戻しを確認してから開始する。構成ごとに同じジョブ集合を入力順で
  グループ分けし、グループ内の全ジョブが終わってから次のグループに進む。
  各ジョブは別の出力、台帳、GPU UUID と cuFEP スケジューラを使う。
  CPU スレッドを分割し、cuFEP が各実行の MPS を管理する。
- GPU 時間は診断を含め、完了分を引いた残りを同時実行数で等分する。
  実時間の残りは共通で、停止の余裕を取れない場合は次の予約を行わない。
  時間切れと計算エラーは個別に記録する。計算を開始した辺は消費済みとする。
- `comparison.json` と各構成の `metrics.json` にコピーと再検証込みの経過時間、
  待ち時間、実行・解析時間、計算失敗、QC 棄却、QC 通過辺数／割当 GPU 時間を
  記録する。元のネイティブ準備時間は、元の `events.jsonl` に同じ絶対パスの
  完了記録がある場合に別記する。記録がない場合は `null` とし、比較で再計算しない。
- 8 枚の結果と他構成の結果は、同じ計算 ID で両方が QC に合格した辺だけ
  ΔΔG の絶対差と SE に対する比を調べる。SE は独立誤差を仮定した目安で、
  系統誤差や共通の乱数による相関を補正しない。未完了・QC 不合格があれば
  終了コード 3 を返す。これらの比較結果は通常探索の昇格に使わない。

両試験の `observability` は割り当てた GPU 上で定期的に観測した VRAM 使用量の
最大値と、観測回数、全対象 GPU の稼働率が 0 だった観測回数、計測エラー回数を
含む。短いピークを見落とす可能性がある。他プロセスの影響も受ける。
割当時間と観測値を区別し、環境情報と試験結果はローカルに保管する。

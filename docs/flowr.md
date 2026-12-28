# FLOWR.ROOT を使う

生成器を `rdkit_local` から `flowr_root` または `hybrid` に変更するときは、
同じコミットから FLOWR.ROOT の重みを含むイメージをビルドする。
入力は PDB、1 分子の SDF、YAML のまま。生成器と Boltz-2 による選別は個別に設定できる。

## ビルド

Linux/amd64、Git、Docker BuildKit、curl、sha256sum または shasum を使う。
リポジトリのルートで実行する。

```bash
scripts/build-docker.sh
BASE_IMAGE=leadopt:dev-gpu IMAGE=leadopt:dev-flowr docker/flowr/build.sh
```

2 行目は [固定版](https://github.com/jule-c/flowr_root/tree/739a33c2aab74d074dd24605b9a2e34dc809ae9c)
のコードと [公開元のチェックポイント](https://github.com/jule-c/flowr_root/blob/739a33c2aab74d074dd24605b9a2e34dc809ae9c/README.md#checkpoints)
を取得する。取得済みの同じ重みはビルド時だけ `FLOWR_CHECKPOINT` に絶対パスを指定できる。
SPINDR の配布ファイル名は `flowr_root_base_spindr.ckpt`。ビルドスクリプトと
実行プロセスの両方が [固定済み SHA-256](../docker/dependencies.lock.json)
の `78ef9ebe4459df1ce2668685785602a37288594db83d2bb5d970c8bc06e1ce9d` を照合する。
読込前にソースのコミットも照合する。異なる重みには自動で切り替えない。

[上流のライセンス](https://github.com/jule-c/flowr_root/blob/739a33c2aab74d074dd24605b9a2e34dc809ae9c/LICENSE)
を `/licenses/FLOWR.ROOT-LICENSE` に保存する。
[別条件の UI](https://github.com/jule-c/flowr_root/blob/739a33c2aab74d074dd24605b9a2e34dc809ae9c/README.md#license)
は組み込まない。上記タグはローカル用で、重みを含むイメージの第三者への配布条件は未確認。
上流の `uv.lock` と `gpu` extra で専用環境を作成し、物性計算と FEP の Python から分離する。

### Boltz-2 と併用する

[通常設定](../examples/leadopt.example.yaml) と [Boltz-2 小規模設定](../examples/leadopt.boltz2.smoke.yaml)
はドッキング後の選別に Boltz-2 を使う。上記の FLOWR.ROOT イメージに推論環境を追加する。

```bash
BASE_IMAGE=leadopt:dev-flowr IMAGE=leadopt:dev-flowr-boltz2 docker/boltz2/build.sh
```

初回の配列データベース取得にはネットワークと大容量の空きが必要になる。
[Boltz-2 のセットアップ](boltz2.md) を参照。探索中は外部サーバーに接続しない。

## 生成方法を選ぶ

使う YAML を `input/constraints.yaml` にコピーし、`generation` 内に次の行を加える。
同名のキーがある場合は既存の行を書き換える。

```yaml
  provider: hybrid
  flowr_mode: substructure_inpainting
  flowr_batch_size: 128
  hybrid_flowr_fraction: 0.5
```

`flowr_root` は試行上限か目標生成数までモデルを使う。`hybrid` は親ごとの今回の
生成枠に `hybrid_flowr_fraction` を掛けて切り上げた回数までモデルを試し、残る枠を
RDKit で補う。構造検査や重複除外があるので、この値は出力に含まれるモデル由来分子の
比率を保証しない。`flowr_batch_size` は各プロセスの試行上限で 1〜1,024、
モデル内部の一度の処理は最大 20 件。生成用に `resources.generation_gpu_limit`
を 1 以上とする。実際に 1 プロセスから見える GPU は 1 枚。

| `flowr_mode` | 変更の決め方 |
|---|---|
| `substructure_inpainting` | 非環単結合から固定部に重ならない小さい側を選ぶ。親の通常の水素を除いた 0 始まりの重原子番号で変更側を渡す |
| `scaffold_elaboration` | モデルが親の骨格を抽出して周囲を変更する |
| `fragment_growing` | 親を残し、1〜5 個かつ重原子数差の範囲内で伸長する |
| `scaffold_hopping` | モデルが官能基を抽出して骨格を生成する。親との類似度と固定部の検査は継続する |

Boltz-2 を併用する場合は、両モデルを含むローカルイメージを指定して起動する。

```bash
LEADOPT_GPU_IMAGE=leadopt:dev-flowr-boltz2 scripts/run-screening.sh \
  input/target.pdb input/seed.sdf input/constraints.yaml results/flowr01
```

[従来の小規模設定](../examples/leadopt.smoke.yaml) など `boltz2.enabled` が無効なら、
追加ビルドを省き、上の `LEADOPT_GPU_IMAGE` に `leadopt:dev-flowr` を指定する。
GPU を使わない `--dry-run` では推論を省く。
通常の起動時は `leadopt-flowr --check` を内部から実行し、CUDA への配置と
重みの読込を検査する。GPU 不足、モデル不在、ハッシュ不一致では混合モードも開始しない。

## バイオアイソスター変換体を使う

[小規模の BioHop 設定](../examples/leadopt.biohop.smoke.yaml) を使う場合は、
既存の `generation` に上記の生成方法を追加する。BioIsosterHopping のコードと規則は
GPU ベースに含まれ、モデル用イメージへ継承される。
親ごとの生成枠を元の親と変換体が共有する。各生成シードに配分された枠の中で
`flowr_root` または `hybrid` を使う。`biohop.template_fraction` は元の親への配分、
`generation.hybrid_flowr_fraction` は混合生成でモデルを試す割合を指定する。

元の親は採用済みの座標を使う。変換体は、反応で保持された 3 個以上の重原子と
元の親の対応を元に [FastMapper の配座生成](https://github.com/ytworks/FastMapper/blob/8aa244f228a5b3fa1554ddca71122afa368fbba2/src/fastmapper/pose.py)
で受容体座標系に配置する。`biohop.num_conformers` は 1 変換体の対応全体で
試す配座数で、既定は 4。構造と原子順、有限な 3D 座標、箱、受容体との衝突、
親との共通部分と初期シード固定部の RMSD を検査する。
合格する配座がなければ、その変換体を使ったモデル推論は行わない。
生成用の配置にはドッキング得点を付けず、RBFE にも渡さない。
変換体自身と生成物は候補として元の親を参照するドッキングでポーズを決める。

## 受け渡しの検証

[ワーカー](../src/leadopt/adapters/flowr_worker.py) は受容体と親の座標・重原子順を
確認し、[上流の入力処理](https://github.com/jule-c/flowr_root/blob/739a33c2aab74d074dd24605b9a2e34dc809ae9c/flowr/gen/utils.py)
と [推論関数](https://github.com/jule-c/flowr_root/blob/739a33c2aab74d074dd24605b9a2e34dc809ae9c/flowr/gen/generate.py)
を使う。100 ステップの既定値で `--final_inpaint` を有効にする。
入力バッチを 1 度だけ処理し、分子への変換に失敗した試行も数える。出力 SDF に
`job_index`、`sample_index`、`mode` を付ける。モデル独自の活性値は書き出さない。

[受け取り側](../src/leadopt/adapters/flowr.py) は、保存した SDF のハッシュ、
ID と試行範囲、構造・電荷・固定部の RMSD を検査する。候補として受け入れた構造は
親別のテンプレートドッキングに渡し、採用ポーズはその工程で改めて選ぶ。
Boltz-2 有効時は一次選別後に親和性を予測し、上位をマッピングに回す。
v2 では RBFE 未評価の候補も次世代の親に使える。最終候補には品質検査済みの
RBFE で初期シード比の改善を確認し、物性と構造の最終条件も満たす必要がある。

以下の独立試験では、固定した cuFEP チェックアウト内の TYK2 データを使用する。
最初の 1 分子だけを切り出し、4 モードで 1 試行ずつ実行する。MD は開始しない。
`CUFEP` は当該チェックアウトのパスを指す。製品版とは別に、重みを含む
ローカルイメージをベースとした試験用イメージを作成する。

```bash
docker build --platform linux/amd64 --build-arg BASE_IMAGE=leadopt:dev-flowr \
  -f docker/test/Dockerfile -t leadopt:test-flowr .
docker run --rm --init --network=none --pull=never --gpus device=0 --shm-size=16g \
  --user "$(id -u):$(id -g)" \
  -v "$CUFEP/examples/rbfe_tyk2:/source/examples/rbfe_tyk2:ro" \
  -e LEADOPT_TEST_FLOWR=1 -e LEADOPT_CUFEP_SOURCE=/source \
  leadopt:test-flowr tests/contracts/test_flowr_worker.py::test_pinned_model_in_all_four_modes
```

## 実機で確認した範囲

以下は BioHop 導入前の結果。固定した重みを使い、上記の 4 方式で GPU 推論の呼び出しを確認した。
別に、3 入力の `hybrid` 実行で 12 回のモデル試行のうち 2 件が構造検査等を通過し、
RDKit 由来の 22 件と合わせて 24 件をドッキングした。生の得点は 23 件、
採用可能なポーズは 20 件だった。この実行では時間上限を小さく設定し、
本計算の停止猶予を確保できない段階で MD 前に終了した。モデル由来の候補について
結合改善が検証されたことを意味しない。

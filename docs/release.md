# GPU イメージの検証と配布

[リリース CI](../.github/workflows/release.yml) は本家の `main` に対する手動実行に限る。
既定の `publish=false` では、ローカルビルド、検証、SBOM と検証記録の保存まで行う。
配布承認を得るまで [公式ビルド](../scripts/build-docker.sh) を利用者側で実行する。
以下のタグ形式は配布時の仕様で、公開実績は示していない。

## 検証手順

1. 信頼できる `main` のみに制限した GitHub Environment `leadopt-gpu` と、専用の
   Linux x64 ランナーを用意する。ラベルは `leadopt-gpu8`、またはリポジトリ変数
   `LEADOPT_GPU_LABEL` で指定する。両ジョブは同じ Docker デーモンを参照する。
   未審査の PR からは使用させない。Docker Engine 29、Buildx、NVIDIA Container Toolkit、
   利用可能な GPU 8 枚、Git、curl、jq、tar と sha256sum を用意する。
   Python と uv は CI が検証用に準備する。利用者の `leadopt run` には不要。
2. CPU 試験後に一度だけビルドし、`docker image inspect` のローカル ID を固定する。
   ビルド時には FastMapper と BioIsosterHopping を完全な Git SHA で取得し、
   `mapper_src` と `biohop_src` の名前で BuildKit に渡す。規則と出典の CSV は
   イメージに含め、`Catalog.validate()` と標準 239 方向・全 528 方向の件数を検査する。
   取得にはネットワークが必要。実行時の規則取得や外部 API 呼び出しは不要。
   [Syft](https://oss.anchore.com/docs/guides/sbom/scan-targets/) の Linux x64 配布物の
   SHA-256 を照合し、その ID を指定して SPDX JSON を生成する。
   [release.py](../scripts/release.py) で配布条件の文書、依存ロック、cuPotential、
   Uni-Dock2 のメタデータを照合する。モデル同梱イメージはここで拒否する。
3. [3 入力の実機試験](../tests/integration/test_gpu_run.py) をネットワーク無効の Docker
   で実行する。TYK2 の 1 辺を既定条件の両脚から解析まで通し、スキップは失敗とする。
   実機のログ、個体識別情報や性能データを成果物に含めない。
4. 合格時の Actions 成果物 `qualification-<完全なコミットSHA>` に
   `leadopt.spdx.json` と `qualification.json` が入る。後者の `image_id`、
   `revision`、`sbom_sha256`、`dependency_lock_sha256`、通知文ごとのハッシュを
   確認する。SBOM の自動検出には漏れがあり得る。ソースだけで同梱する FastMapper、
   BioIsosterHopping と各バイナリは [固定値](../docker/dependencies.lock.json) も併せて調べる。

## 配布前の確認事項

| 対象 | 確認先と扱い |
|---|---|
| leadopt、ankyra、FastMapper、cuFEP | 各プロジェクトは Apache-2.0。イメージの `/licenses` に各 LICENSE を保持する。ベースのライセンス表示は派生イメージ全体の許諾に流用しない。 |
| BioIsosterHopping | [固定版の LICENSE](https://github.com/ytworks/BioIsosterHopping/blob/090a0ba2aac4fd64eddb711875aa22141a00845c/LICENSE) は Apache-2.0。`/licenses/BioIsosterHopping-LICENSE` の SHA-256 を配布検証で照合する。規則、出典、比較データの再配布条件も個別に確認する。 |
| CUDA、互換ライブラリ、Conda の CUDA 依存 | [NVIDIA SDK 契約 §1.1 と CUDA 補足](https://docs.nvidia.com/cuda/eula/index.html) の対象版、再配布可能なファイル一覧、アクセス条件、通知義務を実ファイルと照合する。ベースイメージの配布条件も確認する。 |
| cuPotential | [ソースの区分](https://github.com/ytworks/cuPotential/blob/92c0a4f298c44a612e984cd0143cce025c6406dc/LICENSE) と [ランタイム契約](https://github.com/ytworks/cuPotential/blob/92c0a4f298c44a612e984cd0143cce025c6406dc/LICENSE-cupo.txt) を分けて確認する。プラグインのソースは Apache-2.0。独自契約の libcupo は §1.1(d) の追加機能、アプリ経由のアクセス、利用者向け契約等の条件と §2 の制限を確認する。§2.12 に関わる性能情報は書面による許可なしに外部提供しない。 |
| Uni-Dock2 | [上流 LICENSE](https://github.com/dptech-corp/Uni-Dock2/blob/76478be3a6d3b5d9f87b4ad57f4ae400df846bd1/LICENSE) は Apache-2.0。固定した conda パッケージの license 欄は空だった。実際に含まれる unidock_engine と unidock_processing 0.6.3 の METADATA にある Apache-2.0 表示、NOTICE と LICENSE、配布パッケージの SHA-256 を照合する。リンク済みライブラリや同梱依存も審査する。 |
| FLOWR.ROOT | [上流の明示範囲](https://github.com/jule-c/flowr_root/tree/739a33c2aab74d074dd24605b9a2e34dc809ae9c#license) では本体が MIT、UI は別条件。外部から取得する重みの再配布条件が確認できるまで [利用者側での追加ビルド](flowr.md) に限定する。 |
| 入力データとその他の依存 | [cuFEP の整理](https://github.com/ytworks/cuFEP/blob/d2fe912b2a01f69135640e07753b3e1c7ebd88b8/docs/LICENSING.md) を参照する。TYK2 を含むベンチマークの MIT 表示は `/opt/cufep/benchmarks/THIRD_PARTY` に保存する。OpenMM、OpenFF、力場、AmberTools、RDKit、Vina、OS パッケージ等の各版について SBOM と原文を照合し、表示、帰属、ソース提供など該当義務を満たす。 |

## 承認済みのイメージだけを配布する手順

- 配布時は `pyproject.toml` の版を正式な `X.Y.Z` とし、ロックを更新して
  `main` の同じコミットに保護タグ `vX.Y.Z` を付ける。開発版は拒否する。
  リリースごとに新しい版を割り当てる。
- [承認者を指定した環境](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments)
  `leadopt-release` のデプロイ対象を `main` に絞る。`publish=true` で開始し、
  検証後の承認待ちで上記の記録と再配布条件を照合する。許諾が揃った場合に限り
  `qualification.json` の `image_id` を環境シークレット
  `LEADOPT_REDISTRIBUTION_IMAGE_ID` に設定して承認する。
  [環境シークレットは対象ジョブの開始時に読み込まれる](https://docs.github.com/en/actions/reference/security/secrets#when-github-actions-reads-secrets)。
  設定漏れ、別の ID、ローカルイメージ消失、タグ不一致ならレジストリへのログイン前に失敗する。
- `packages: write` は配布ジョブのみに与える。`ghcr.io/ytworks/leadopt` の
  `X.Y.Z-gpu` と `sha-<完全なコミットSHA>-gpu` に同じローカル ID を付け、
  Linux/amd64 のみを送信する。[Buildx による照合](https://docs.docker.com/reference/cli/docker/buildx/imagetools/inspect/)
  で両タグの manifest digest が一致し、検証した実体に対応することを確認する。
  従来の Docker 保存方式では config digest、containerd ではプラットフォームの
  manifest digest を照合する。片方の送信や照合に失敗した場合にタグが残り得る。
  配布成功と扱わずレジストリの内容を調査する。
- 成果物 `registry-<完全なコミットSHA>/registry.json` の `immutable_reference`
  が取得用の `ghcr.io/ytworks/leadopt@sha256:…`。検証記録と共に保管する。
  成果物の保持期間は最大 90 日の設定。長期保存時は期限内に管理先に移す。

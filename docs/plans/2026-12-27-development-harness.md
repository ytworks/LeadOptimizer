# 最小限の開発ハーネス

Status: In progress

## 背景

LeadOptimizer は README とライセンスだけの状態から始まる。開発者、Claude Code、
Codex がセッションをまたいで作業を引き継げるように、共通の指示と進捗の記録を用意する。
構成は [cuFEP の開発ハーネス](https://github.com/ytworks/cuFEP/blob/d2fe912b2a01f69135640e07753b3e1c7ebd88b8/CLAUDE.md) を参考にする。

## 方針

1. `AGENTS.md` から `CLAUDE.md` を参照し、作業開始時に読むもの、テスト方針、
   コミットと PR の手順を共有する。重要な変更には日付付きの計画書を残す。
2. 進捗は `PROGRESS.md` に英語で記録する。製品目標と現状は更新し、履歴は新しい順に追記する。
3. Python 標準ライブラリで進捗を検査する。Claude Code の SessionStart では警告を表示し、
   PR と main への push では GitHub Actions で検査と単体テストを実行する。

## 守る条件

- 進捗の見出しは Product、Current Status、Change Log の順とする。
  本文の上限は順に 25 行、80 行、10 件とし、ファイル全体は 200 行以内とする。
- 履歴の退避時は最新 5 件を残し、古い記録を原文のまま保存する。
- 製品仕様と実装環境は未定。Docker、GPU、アプリ用 lint、分野固有のルール、
  日英 README の照合は、今回の対象から外す。

## 検証

- `python3 scripts/check_progress_size.py` でリポジトリの進捗を検査する。
- `python3 -m unittest discover -s tests -v` で各上限の境界、節の欠落・重複・順序違反、
  コードブロック内の見出しを確認する。
- 検査に失敗しても起動時のフックは警告を出して正常終了することを確認する。
- `git diff --check origin/main...HEAD` で差分を検査し、計画書と実装をまとめた PR で
  CI の結果とレビューを確認する。

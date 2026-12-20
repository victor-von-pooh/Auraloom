#!/usr/bin/env bash
# 音声, モデルの重み, data/ の中身が Git に入っていないことを確かめるスクリプト
#
# 入っていたらそのパスを出して失敗する. 手元では次のように確かめられる
#   bash .github/no_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."

found=$(git ls-files | grep -iE '\.(wav|flac|mp3|m4a|ogg|opus|pt|pth|ckpt|safetensors|bin|npy|npz)$|^data/|^outputs/' \
  | grep -vx 'data/README.md' || true)

if [ -n "$found" ]; then
  echo "Git に入れてはいけないファイルがあります"
  echo "$found"
  exit 1
fi
echo "音声, モデルの重み, data/ の中身は Git に入っていません"

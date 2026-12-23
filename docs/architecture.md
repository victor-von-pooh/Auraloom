# Sonalith のアーキテクチャ (仮案)

Sonalith をどういう構成にするかの, 現在の案をまとめる. 案は固まっていない. 試してわかったことに合わせて, この文書と図を更新していく.

![Sonalith のアーキテクチャの仮案](architecture.png)

## 図の見方

- 下から上へ, 音声, Encoder, 潜在表現, 統合, 出口の順に流れる
- 実線は, 今の案として置いている部分
- 灰色の点線は, 決まっていない部分
- 赤い点線は, 途中の層から取り出す経路の候補

## 考え方

音声には, 内容のほかに, 話し方, 声の高さ, 発音, 声質などの情報が入っている. 1 つの Encoder で全てを取ろうとせず, 観点の違う複数の Encoder を並べる. Encoder が何を残すかは学習の目的で決まるので, 目的の違うものを組み合わせる.

## Encoder

| 観点 | Encoder | 選んだ理由 |
| --- | --- | --- |
| 内容 | Whisper の Encoder | 書き起こしで学習している. 最後の層は, 同じ文を近くに集める |
| 話し方 | 日本語の HuBERT | 隠した部分の音を当てる学習をしている. 声の性質を最後の層まで持つ |
| 高さ, 発音, 声質 | 学習しない計測 | 何を表すかが最初から分かっている. 学習の目的に左右されない |

計測は, 高さ (基本周波数), フォルマント, 声質の 3 つを入れている. 間やリズムの計測は, まだ入れていない.

## 潜在表現

- 観点ごとに分けて持つ. 1 つに混ぜない
- どの表現も 20 ミリ秒ごとにそろえる. Whisper の Encoder, HuBERT, 計測は, いずれも 20 ミリ秒ごとに出力する

## 出口

タスクごとに, 潜在表現を読む部分を付ける.

- 書き起こし: Whisper の Decoder
- 感情や調子など: 小さな分類器
- 音声理解: LLM への接続 (将来)

## 決まっていないこと

- **どの層を取り出すか**. Whisper は最後の層で音の性質を捨てるので, 内容には最後の層を使う. HuBERT は, どの層を使うかを決めていない
- **途中の層を別の観点として使うか**. 音の性質は, Whisper の層 4 から 16 と, HuBERT の層 0 から 3 に最もよく入っている. 図の赤い点線は, これを取り出す経路の候補
- **どの計測を持つか**. 大きさとスペクトルの傾きは, 学習した表現からほぼ取れる. 高さ, フォルマント, 周期の際立ちは, 取り切れないので計測として持つ意味がある
- **統合の方法**. タスクごとに観点を重み付けするのか, 射影して 1 つにするのか
- **LLM への接続の方法**

## 根拠

この案は, 次のノートブックの結果に基づく. いずれも合成音声での結果で, 自分の声では確かめていない.

- [notebooks/latent_differences.ipynb](../notebooks/latent_differences.ipynb): Whisper, HuBERT, 高さの計測の表現の違い
- [notebooks/classical_measures_in_latents.ipynb](../notebooks/classical_measures_in_latents.ipynb): 計測が, Whisper と HuBERT のどの層から読み取れるか

構造が効く理由の整理は [survey/speech-architecture-mechanisms.md](survey/speech-architecture-mechanisms.md), 設計の候補は [survey/sonalith-design-options.md](survey/sonalith-design-options.md) にある.

## 更新のしかた

図は [scripts/draw_architecture.py](../scripts/draw_architecture.py) で描いている. 案を変えたら, スクリプトとこの文書を直し, 図を描き直す.

```sh
uv run python scripts/draw_architecture.py
```

図の日本語のフォントに macOS の Hiragino Sans を使うので, Mac で実行する.

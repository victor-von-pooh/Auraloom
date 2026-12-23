# Auraloom

音声から有用な情報・表現を抽出し, それらを活用してさまざまなタスクを実行する音声理解システムを構築するプロジェクト.

## 目指すもの

音声には, 発話内容だけでなく, 話者の声質, 発音, イントネーション, 感情など, さまざまな情報が含まれている.
Auraloom では, これらの情報を適切に捉え, 複数のタスクに活用できる音声表現の獲得と, それを利用するシステムの構築を目指す.
最終的には, 単純な文字起こしにとどまらず, 音声の内容理解, 要約, 質問応答など, さまざまな音声関連タスクに対応できる仕組みへ発展させる.

## Sonalith

Sonalith は, Auraloom で開発するモデル・技術基盤の名称.
音声から有用な表現を獲得し, それらをさまざまなタスクで利用できるモデルの構築を目指す.
Encoder, 潜在表現, Decoder などの構成や学習方法については, 開発を進めながら検討・改善していく.

## 基本方針

- **Personalization**: 個人の声質, 発音, イントネーションなどの音声特性に適応する.
- **Representation Learning**: 音声に含まれる多様な情報を捉え, タスクに有用な表現を獲得する.
- **Audio-Language Alignment**: 音声表現と言語表現の対応付けを行い, 言語モデルなどとの連携を目指す.
- **Modularity**: Encoder, 潜在表現, Decoder などを柔軟に組み合わせ, さまざまなタスクに対応できる構造を目指す.

## 最初の目標

まずは, 自分の音声に最適化されたローカル完結型の音声認識システムを構築する.
特定の利用シーンには限定せず, 自分の発話を高精度に文字起こしできることを目指す. 初期段階では, フィラーや言い淀みなども含め, 発話内容をできるだけ忠実に保持する文字起こしを対象とする.
このシステムを通じて, 個人の音声特性への適応方法や, 音声表現の獲得・活用方法を検討する.

## 今後の方向性

現時点では, 次のような段階での発展を想定している.

1. **Baseline**: 既存の音声認識モデルを利用したベースラインの構築と評価.
2. **Personalization**: 個人の音声特性に適応した音声認識の実現.
3. **Representation Learning**: 音声に含まれる多様な情報を捉える表現の獲得と活用.
4. **Audio-Language Integration**: 音声表現と言語モデルを接続し, 文字起こしを超えた音声理解へ発展.
5. **Generalization**: 複数の音声関連タスクに対応できる汎用的なシステムへの発展.

これらは現時点での構想であり, 開発や検証を通じて適宜見直す.

## 技術的な関心

- 個人音声への適応と音声認識性能の改善
- 複数 Encoder による異なる観点からの音声特徴の抽出
- 音声情報の分離・統合と潜在表現の設計
- 音声表現と言語表現の対応付け
- モジュール化された音声理解アーキテクチャの設計
- 複数タスクに対する音声表現の汎用性

## 開発の進め方

既存のモデルや技術を活用しながら, 段階的にシステムを構築する.
既存技術で十分に実現できない部分については, 独自のモデルや学習方法を検討する.
また, 開発過程で行った実験や設計上の判断, そこから得られた知見を記録し, 継続的な改善と今後の発展に活用する.
## リポジトリの構成

```
Auraloom/
├── src/sonalith/   Sonalith 本体のコード(Python パッケージ)
│   ├── whisper/    Whisper を部品ごとのクラスに分けて書いたコード
│   └── hubert/     HuBERT を部品ごとのクラスに分けて書いたコード
├── scripts/        録音や評価など, まとまった機能を通して実行するスクリプト
├── notebooks/      モデルを作る段階で試すノートブック
├── configs/        複数の実験で共有する設定
├── experiments/    出来上がったモデルの精度を検証した記録
├── docs/
│   ├── architecture.md  Sonalith のアーキテクチャの現在の案と図
│   ├── decisions/  設計上の判断の記録
│   └── survey/     サーベイの報告と調査メモ
├── data/           音声データ(Git の管理対象外)
├── outputs/        モデルの重みなど実験の生成物(Git の管理対象外)
├── CLAUDE.md       作業の方針
└── CODING_STYLE.md コードの書き方
```

## セットアップ

[uv](https://docs.astral.sh/uv/) を使う.

```sh
uv sync
```

## Whisper を部品ごとに動かす

Whisper を, 部品ごとの PyTorch のクラスに分けて書いてある (`src/sonalith/whisper/`).

| ファイル | 中身 |
| --- | --- |
| `ops.py` | 重みを持たない演算 (マスク, 対数メル, 位置の番号, ヘッドの分割と結合) |
| `units.py` | 部品 (`Attention`, `FeedForward`, `EncoderLayer`, `DecoderLayer`, `Frontend`, `Encoder`, `Decoder`, `Whisper`) |
| `pretrained.py` | 公開されている重みの読み込み (`tiny` と `large-v3-turbo`) |
| `decode.py` | トークンを 1 つずつ選んで書き起こす手順 |

```python
import torch

from sonalith.whisper import decode, pretrained, units

model = pretrained.build_whisper("tiny")       # 重みを読んだモデル全体
waveform = torch.zeros(1, units.N_SAMPLES)     # 16 kHz で 30 秒の波形
tokens = torch.tensor([[50258]])               # ここまでのトークン

with torch.no_grad():
    # 全体を計算
    logits = model(waveform, tokens)

    # 前処理, Encoder, Decoder を 1 つずつ計算
    mel = model.frontend(waveform)
    memory = model.encoder(mel)
    logits = model.decoder(tokens, memory)

    # Encoder の全ての層の出力と, 最初の層の注意の重み
    hidden_states = model.encoder.forward_layers(mel)
    layer = model.encoder.layers[0]
    normed = layer.norm1(hidden_states[0])
    output, weights = layer.attn(normed, normed)

# 部品を単独で作って計算 (重みは乱数の初期値)
attention = units.Attention(d_model=384, heads=6)
output, weights = attention(torch.randn(1, 5, 384), torch.randn(1, 9, 384))
```

書き起こしは `decode.transcribe` で行う. スコアが最大のトークンを 1 つずつ選ぶだけの単純な手順で, 30 秒を超える音声は扱わない.

部品ごとの出力が元の Whisper と一致することは, [notebooks/whisper_parts_match.ipynb](notebooks/whisper_parts_match.ipynb) で確かめている. 部品を変えたときは, このノートブックを流し直す.

学習には [ML-Studio](https://github.com/victor-von-pooh/ML-Studio) を使う. 導入は ML-Studio の README に従う.

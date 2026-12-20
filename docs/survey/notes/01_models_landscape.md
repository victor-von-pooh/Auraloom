# 音声認識・音声基盤モデルの全体像（2026年12月時点, 日本語重視）

調査日: 2026-12-20.

この文書での区別:

- **Cited Findings** = 今回のセッションで出典ページを実際に取得して確認した事実（URL 付き）. 「検索要約のみ」と書いたものは, 検索結果の要約で見ただけで原典本文は未取得.
- **Inferences** = 調査者（私）の推論.
- **Gaps** = 確認できなかったこと. このうち「既有知識（未再検証）」と書いた項目は, 調査者の学習知識（〜2026年前半）に基づく記述で, 今回は原典を再取得していない. URL は原典の所在を示すだけで, 内容の検証を意味しない.

数値の注意: 日本語 CER は正規化（句読点, 数字表記, 漢字/かな）で数ポイント動く. 異なる出典の数値を横に並べて比較してはいけない. 同一出典内の比較だけが意味を持つ.

---

## 1. Whisper 系（large-v2 / v3 / turbo / distil / kotoba / 実行系）と後継の有無

### Takeaway
OpenAI は 2026年12月時点でも Whisper のオープンな後継を出しておらず（後継は API 専用）, 公開重みとしては large-v3 / large-v3-turbo が最新のまま. 日本語では large-v3 が読み上げ系で依然トップ級, kotoba-whisper は ReazonSpeech（テレビ音声）ドメインでは強いが, ドメイン外では large-v3 を上回らない.

### Cited Findings
- Whisper は Transformer の encoder-decoder（seq2seq）. サイズ別パラメータ数: tiny 39M / base 74M / small 244M / medium 769M / large・large-v2・large-v3 1550M / large-v3-turbo 809M — [HF: openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)
- large-v3-turbo は large-v3 のデコーダを 32 層から 4 層に減らしたもので, それ以外は同一. 「軽微な品質低下」と引き換えに高速. ライセンスは MIT. カード冒頭では「500万時間超のラベル付きデータで学習」と記載 — [HF: openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)
- Whisper の既知の弱点（モデルカード記載）: ハルシネーション, 繰り返し生成, 言語・アクセント間の精度差, そのままではリアルタイム不可 — [HF: openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)
- kotoba-whisper-v2.0: 教師 = large-v3. 生徒 = large-v3 のエンコーダ全体 + 2 層デコーダ（large-v3 の最初と最後の層で初期化）. 756M パラメータ. 学習データは ReazonSpeech `all` サブセット（WER>10 の書き起こしを除外, 7,203,957 クリップ）. large-v3 比 6.3 倍速. Apache-2.0 — [HF: kotoba-tech/kotoba-whisper-v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0)
- kotoba-whisper-v2.0 カードの自己申告 CER（%）. 列は CommonVoice 8 ja test / JSUT Basic 5000 / ReazonSpeech held-out — [HF: kotoba-tech/kotoba-whisper-v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0)

  | モデル | CV8 | JSUT | ReazonSpeech |
  |---|---|---|---|
  | kotoba-whisper-v2.0 | 9.2 | 8.4 | 11.6 |
  | kotoba-whisper-v1.0 | 9.4 | 8.5 | 12.2 |
  | whisper-large-v3 | 8.5 | 7.1 | 14.9 |
  | whisper-large-v2 | 9.7 | 8.2 | 28.1 |
  | whisper-medium | 11.5 | 10.0 | 33.2 |
  | whisper-small | 15.1 | 14.2 | 41.5 |

- kotoba-whisper-v2.1 は v2.0 に stable-ts と句読点付与を組み合わせたパイプライン. faster-whisper 用重みと whisper.cpp 用 ggml 重みが別リポジトリで提供されている — [HF: kotoba-tech/kotoba-whisper-v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0)
- kotoba-whisper-v2.2 は v2.0 の重みに話者分離（pyannote / diarizers）と句読点付与（punctuators）を後処理として足したパイプラインで, 音響モデル自体は v2.0. Apache-2.0. カードに評価値はない — [HF: kotoba-tech/kotoba-whisper-v2.2](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.2)
- 第三者評価（クラスメソッド, 2026-09-01, FLEURS ja test 650 件, L40S）: Normalized CER は Whisper large-v3 4.49% / large-v3-turbo 4.81% / Parakeet TDT-CTC 0.6B ja 5.94% / Kotoba-Whisper v2.2 6.92% / ReazonSpeech K2 v2 9.40% / Nemotron 3.5 ASR Streaming 0.6B 13.31%. 著者は「日本語特化だから高精度とは限らない」「FLEURS は明瞭な読み上げで, 自由発話の精度は示さない」と明記 — [DevelopersIO](https://dev.classmethod.jp/articles/japanese-asr-l40s-fleurs-benchmark/)
- OpenAI の 2026 年の後継は GPT-Realtime-Whisper（Realtime API のストリーミング STT, $0.017/分）で, クローズドなホスト型（検索要約のみ, 原典未取得）— [alphasignal](https://alphasignal.ai/model/openai-ships-gpt-realtime-whisper-to-replace-batch-transcription-with-live), [Azure カタログ](https://ai.azure.com/catalog/models/gpt-realtime-whisper)
- gpt-4o-transcribe 系は 2025年3月に API として導入（検索要約のみ）— [TechCrunch](https://techcrunch.com/2025/03/20/openai-upgrades-its-transcription-and-voice-generating-ai-models/)
- Hugging Face の OpenAI 組織に並ぶ音声認識モデルは Whisper 系（large-v3, large-v3-turbo 含む）のまま（検索要約のみ）— [HF: OpenAI](https://huggingface.co/OpenAI)
- Whisper と同型で学習データ・コードまで公開したモデルとして AI2 の OLMoASR がある（検索要約のみ）— [allenai.org](https://allenai.org/blog/olmoasr)
- CSJ（講演の自由発話）では Whisper large-v3 の CER が 16.5〜18.4% と報告され, フィラーや言い淀みを Whisper が削除しがちな点が指摘されている（検索要約経由. Whale 論文本文の該当表は未取得, アブストラクトは取得済）— [arXiv:2506.01439](https://arxiv.org/abs/2506.01439)

### Inferences
- 「Whisper から始める」前提なら, ベースは **large-v3-turbo（速度優先）か large-v3（精度優先）** の二択. kotoba-whisper は「デコーダ 2 層に蒸留 + テレビ音声で学習」なので, 自分の声・自由発話への適応の出発点としては, 汎用性の高い large-v3 / turbo の方が無難と考える（FLEURS と JSUT/CV8 の両方で kotoba は large-v3 に負けている）.
- Whisper は弱教師あり学習で「読みやすく整えた字幕」を出す傾向があり, フィラーを落とす. 自由発話を「言った通り」に書き起こしたいのか「整文」したいのかを先に決めないと, CER の定義自体が定まらない. これは評価設計上の最初の分岐点.
- OpenAI が重みを出さなくなったため, 「Whisper の後継」に当たるオープンモデルは他社（Cohere, Alibaba, NVIDIA, Mistral）から出ている（4 節・5 節参照）.

### Gaps
- large-v3 の学習データ内訳（弱ラベル 100 万時間 + 擬似ラベル 400 万時間）, メルビン数（v3 は 128）は既有知識（未再検証）. 所在: [GitHub openai/whisper](https://github.com/openai/whisper), [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
- distil-whisper（英語中心の蒸留, デコーダ 2 層, MIT）, faster-whisper（CTranslate2 による再実装, Mac では CPU 実行のみで Metal 非対応）, whisper.cpp（C/C++ 実装, Metal と Core ML エンコーダに対応, MIT）は既有知識（未再検証）. 所在: [arXiv:2311.00430](https://arxiv.org/abs/2311.00430), [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper), [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp)
- kotoba-whisper の v2.2 より後の版, bilingual 版の現状は確認できなかった.
- GPT-Realtime-Whisper の公式発表ページは未取得（二次情報のみ）.
- CSJ や CEJC（日常会話コーパス）で kotoba-whisper / turbo を直接比較した公開結果は見つからなかった.

---

## 2. 自己教師あり（SSL）エンコーダと日本語事前学習版

### Takeaway
日本語で事前学習された SSL エンコーダは, rinna（HuBERT, ReazonSpeech v1 約 1.9 万時間）, Reazon（wav2vec 2.0, ReazonSpeech v2.0）, kushinada（HuBERT Large, テレビ放送 62,215 時間）が Apache-2.0 で公開されている. これらは単体では文字を出さず, 「音声表現の土台」として下流に CTC ヘッド等を載せて使う.

### Cited Findings
- rinna/japanese-hubert-base / large: ReazonSpeech v1 の約 19,000 時間で事前学習. Base は 12 層 12 ヘッド, Large は 24 層 16 ヘッド. fairseq 公式コードで学習. Apache-2.0（検索要約経由）— [HF: rinna/japanese-hubert-base](https://huggingface.co/rinna/japanese-hubert-base), [HF: rinna/japanese-hubert-large](https://huggingface.co/rinna/japanese-hubert-large/raw/main/README.md)
- reazon-research/japanese-wav2vec2-large: ReazonSpeech v2.0 で事前学習した wav2vec 2.0 Large. Apache-2.0（検索要約経由）. 公開告知は 2024-10-21 — [HF: reazon-research/japanese-wav2vec2-large](https://huggingface.co/reazon-research/japanese-wav2vec2-large), [ReazonSpeech プロジェクト](https://research.reazon.jp/projects/ReazonSpeech/)
- Reazon は wav2vec2 と HuBERT のコレクションを HF 上に持つ（検索結果で存在のみ確認）— [wav2vec2 collection](https://huggingface.co/collections/reazon-research/wav2vec2), [hubert collection](https://huggingface.co/collections/reazon-research/hubert)
- imprt/kushinada-hubert-large: 日本のテレビ放送音声を VAD で区切った 62,215 時間で事前学習した HuBERT Large. fairseq で学習. Apache-2.0. ダウンロードは gated（HF ログインと情報共有への同意が必要）. 評価値の記載なし — [HF: imprt/kushinada-hubert-large](https://huggingface.co/imprt/kushinada-hubert-large)
- ReazonSpeech コーパス自体は 35,000 時間, ライセンスは CDLA-Sharing-1.0 だが, 利用は著作権法 30 条の 4（情報解析）の範囲に限定 — [ReazonSpeech プロジェクト](https://research.reazon.jp/projects/ReazonSpeech/)
- SSL エンコーダ（w2v-BERT）を教師あり ASR の土台に使う実例: Whale は w2v-BERT + E-Branchformer の encoder-decoder（CTC/attention 結合復号）で, CSJ eval3 で CER 3.4% を報告し, Whisper large-v3 と OWSM v3.1 を上回ると主張. 著者は Kashiwagi, Futami, Tsunoo, Asakawa. 公開コーパス + 社内データで学習. 重み公開の記載なし — [arXiv:2506.01439](https://arxiv.org/abs/2506.01439)
- 音声 LLM のサーベイでは, 連続特徴の供給源として「SSL モデル（wav2vec 2.0, HuBERT, WavLM）」「教師ありモデル（Whisper, USM）」「コーデックのエンコーダ」が並列に挙げられている — [arXiv:2504.08528](https://arxiv.org/html/2504.08528v1)
- 低資源・方言 ASR では wav2vec 2.0 / XLSR の適用が標準的手法として引かれている（言語処理学会 2026 の方言 ASR 論文の関連研究節）— [ANLP 2026 C1-7](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/C1-7.pdf)

### Inferences
- 「後で音声理解へ広げる」目的なら, Whisper エンコーダ（教師あり, 言語内容寄り）と SSL エンコーダ（HuBERT/WavLM, 話者性や韻律も残る）の両方が「表現の供給源」候補. 現行の音声 LLM の多くは Whisper 系または独自の教師ありエンコーダを使っており（5 節）, SSL 単独を LLM に直結する例は少数派に見える.
- 日本語 SSL モデルは 3 系統とも学習データがテレビ放送由来. 個人の自由発話（近接マイク, 独話・会話）とは音響・話し方が違うため, 効果は自分のデータで測る必要がある.
- CSJ で 3〜5% という Whale の結果は, 「日本語自由発話に合うデータで学習すれば Whisper の 16〜18% を大幅に下回れる」ことを示唆する. ただし CSJ を学習に含むモデルと含まない Whisper の比較なので, ドメイン内/外の差が大きく寄与しているはず.

### Gaps
- 既有知識（未再検証）: wav2vec 2.0（CNN + Transformer, マスク + 対照学習. [arXiv:2006.11477](https://arxiv.org/abs/2006.11477)）, HuBERT（k-means 疑似ラベルのマスク予測. [arXiv:2106.07447](https://arxiv.org/abs/2106.07447)）, WavLM（HuBERT + 雑音/重畳音声でのデノイジング, 話者系タスクに強い, 94k 時間. [arXiv:2110.13900](https://arxiv.org/abs/2110.13900)）, data2vec（教師モデルの潜在表現を回帰. [arXiv:2202.03555](https://arxiv.org/abs/2202.03555)）, BEST-RQ（固定ランダム射影量子化器のラベルを予測, Google USM の事前学習法. [arXiv:2202.01855](https://arxiv.org/abs/2202.01855)）, w2v-BERT 2.0（対照 + MLM, 450 万時間・143 言語, SeamlessM4T v2 のエンコーダ, MIT. [arXiv:2312.05187](https://arxiv.org/abs/2312.05187), [HF: facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0)）.
- reazon-research/japanese-wav2vec2-large の正確な学習時間, Reazon HuBERT 版の詳細, 各日本語 SSL モデルの下流 ASR 精度の横並び比較は確認できなかった.
- rinna の wav2vec2 / data2vec-audio 日本語版の現状は未確認.
- 2025〜2026 年に新しい日本語 SSL モデルが出たかは確認できなかった.

---

## 3. CTC / Transducer / AED 系（Parakeet, Canary, ReazonSpeech, OWSM, SenseVoice, Moonshine ほか）

### Takeaway
日本語で実用になる非 Whisper 系は, NVIDIA Parakeet TDT-CTC 0.6B ja（FastConformer, 圧倒的に速い, CC-BY-4.0）, ReazonSpeech v2 の 3 実装（NeMo / k2 / ESPnet, Apache-2.0）, そして 2026 年登場の Cohere Transcribe（FastConformer エンコーダ + 軽量デコーダ, Apache-2.0, 日本語対応）. Parakeet の多言語版 v3 は欧州 25 言語のみで日本語非対応.

### Cited Findings
- Open ASR Leaderboard の総括: 英語精度は「Conformer エンコーダ + LLM デコーダ」が首位, CTC / TDT デコーダは誤り率がやや高い代わりに 10〜100 倍のスループット. 長尺では Whisper large-v3 がオープンモデル中で最良（WER 6.43, RTFx 68.56. Parakeet CTC 1.1B は WER 6.68, RTFx 2793.75）— [HF blog (2025-11-21)](https://huggingface.co/blog/open-asr-leaderboard)
- nvidia/parakeet-tdt_ctc-0.6b-ja: Hybrid FastConformer TDT-CTC（XL, 約 0.6B）. ReazonSpeech v2.0（3.5 万時間超）で学習. SentencePiece 3,072 語彙. 句読点付きで出力. CC-BY-4.0. 自己申告 CER（TDT）: JSUT basic5000 6.4 / CV8 test 7.1 / CV16.1 test 13.2 / TEDxJP-10k 9.0 — [HF: nvidia/parakeet-tdt_ctc-0.6b-ja](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja)
- 第三者評価で Parakeet ja は FLEURS Normalized CER 5.94%, RTF 0.000403（large-v3 の約 19 倍速）, VRAM 5.5GiB — [DevelopersIO](https://dev.classmethod.jp/articles/japanese-asr-l40s-fleurs-benchmark/)
- ReazonSpeech の公開モデルは reazonspeech-nemo-v2 / reazonspeech-k2-v2 / reazonspeech-espnet-v2（すべて Apache-2.0）. v2.0 は 2024-02-14, v2.1 は 2024-08-01. プロジェクトページの最新ニュースは 2024-12 で, それ以降の ASR モデル更新は載っていない — [ReazonSpeech プロジェクト](https://research.reazon.jp/projects/ReazonSpeech/)
- ReazonSpeech K2 v2 は sherpa-onnx で動作し, FLEURS Normalized CER 9.40% — [DevelopersIO](https://dev.classmethod.jp/articles/japanese-asr-l40s-fleurs-benchmark/)
- Parakeet TDT 0.6B v3 は欧州 25 言語, v2 は英語のみ（mlx-audio のモデル表, 検索要約経由）— [mlx-audio docs](https://blaizzy.github.io/mlx-audio/models/)
- NVIDIA Nemotron 3.5 ASR Streaming 0.6B（2026 年）は日本語を含むが, FLEURS ja の Normalized CER は 13.31%（offline）で上位モデルに劣る. しかも FLEURS を学習に含む — [DevelopersIO](https://dev.classmethod.jp/articles/japanese-asr-l40s-fleurs-benchmark/)
- Cohere Transcribe（cohere-transcribe-03-2026）: 約 2B, Conformer エンコーダ（パラメータの大半）+ 軽量 Transformer デコーダの AED, スクラッチから教師あり学習. 14 言語（日本語含む）. Apache-2.0（gated）. 制約: 言語は事前指定（自動判定なし）, タイムスタンプなし, 非音声区間を書き起こしがちなので VAD 推奨 — [HF: CohereLabs/cohere-transcribe-03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
- Cohere Transcribe 2.0（技術報告の日付 2026-12-07）: 2B（Nano は 450M）, FastConformer エンコーダ + GQA 付き軽量デコーダ, 単語タイムスタンプ（10ms）, 強制アライメント, 言語自動判定, verbatim / clean の書き起こしモード切替. **FLEURS 日本語 CER 2.28（Nano 4.17）**（自己申告）. Open ASR Leaderboard 英語平均 WER 4.39%（公開 7 セット）. Apache-2.0 — [HF: CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- Moonshine: 日本語専用の tiny / base（base は 61M, 英語 base からのファインチューン）が公開されている. Fleurs ja で moonshine-tiny-ja の CER 17.87（whisper tiny 47.2, whisper medium 11.5）. GGUF 変換ページではライセンスが Moonshine AI Community License と記載（論文は「寛容なオープンソースライセンス」と記載, 検索要約経由）— [arXiv:2509.02523](https://arxiv.org/abs/2509.02523), [HF: UsefulSensors/moonshine-tiny-ja](https://huggingface.co/UsefulSensors/moonshine-tiny-ja), [HF: cstr/moonshine-base-ja-GGUF](https://huggingface.co/cstr/moonshine-base-ja-GGUF)
- OWSM 系は CSJ で CER 20〜30% と報告されている（検索要約経由, Whale 論文）— [arXiv:2506.01439](https://arxiv.org/abs/2506.01439)
- Canary-Qwen-2.5B は英語のみで日本語非対応（二次情報の検索要約のみ）— [marktechpost](https://www.marktechpost.com/2026/07/23/best-open-speech-recognition-asr-models-in-2026-wer-languages-latency-and-license-compared/)（本文は 403 で取得不可）
- 自然会話 20 本・約 10 分での個人ベンチ（2026-02, 二次まとめ経由）: 総合では whisper-large-v3-turbo と qwen3-asr-1.7b が良く, 速度は parakeet, 日本語ドメイン適応の候補として reazonspeech-espnet-v2. 固有名詞 F1 は Whisper 0.60, Qwen3-ASR 1.7B 0.58, Parakeet / ReazonSpeech は 0.15〜0.25 — [scrapbox まとめ](https://scrapbox.io/tomiokario/ASR)

### Inferences
- 出力機構の整理: (a) CTC = フレームごとに独立に文字/blank を出す. 最速だが言語モデル的な補正が弱い. (b) Transducer / TDT = 直前の出力に条件付けし, TDT は「何フレーム飛ばすか」も予測して高速化. ストリーミング向き. (c) AED（Whisper, Cohere, Canary）= 自己回帰デコーダが文全体を見て生成. 精度と表記の自然さが高いが, ハルシネーションと速度が弱点. (d) LLM デコーダ（5 節）= AED のデコーダを事前学習済み LLM に置き換えたもの.
- 固有名詞 F1 で CTC/Transducer 系が AED/LLM 系に大きく負けている（0.15〜0.25 対 0.6）という個人ベンチの結果は, 日本語では「漢字かな交じり・英字の表記選択」に言語モデル能力が効くことと整合する. サンプルが小さいので仮説レベル.
- 2026 年末時点で「Whisper 型（AED）の正統進化」に最も近いオープンモデルは Cohere Transcribe 2.0. verbatim モードを持つ点は自由発話用途に直接関係する. ただし日本語 CER 2.28 は FLEURS（読み上げ）の自己申告で, 第三者の日本語評価は見つかっていない.
- ReazonSpeech は 2024 年以降モデル更新が見当たらず, 「日本語専用オープンモデル」の最前線は NVIDIA Parakeet ja と多言語大規模モデルに移っている.

### Gaps
- 既有知識（未再検証）: Canary 1B / 1B-v2 / Flash（FastConformer + Transformer デコーダの AED, 欧州言語中心. [arXiv:2406.19674](https://arxiv.org/abs/2406.19674)）, OWSM v3.1 / v4（ESPnet, E-Branchformer, Whisper 型を公開データで再現, CTC 版もある. [arXiv:2401.16658](https://arxiv.org/abs/2401.16658)）, SenseVoice-Small（非自己回帰のエンコーダのみ, 中/英/日/韓/粤の 5 言語, 感情・音響イベントも出力. [arXiv:2407.04051](https://arxiv.org/abs/2407.04051), [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice)）, TDT（[arXiv:2304.06795](https://arxiv.org/abs/2304.06795)）, FastConformer（[arXiv:2305.05084](https://arxiv.org/abs/2305.05084)）. SenseVoice の日本語 CER とライセンスは今回確認できなかった.
- ReazonSpeech 各モデルのパラメータ数・アーキテクチャ詳細と公式 CER は, プロジェクトページでは画像のみで数値を取得できなかった.
- Cohere Transcribe の学習データは非公開. 日本語の自由発話での性能は不明.
- Nemotron 3.5 ASR の公式モデルカードは未取得（第三者記事経由のみ）.

---

## 4. 日本語 ASR のリーダーボードとベンチマーク（2026 年）, 自由発話で強いモデル

### Takeaway
日本語を含む統一的な公開リーダーボードは見つからなかった（Open ASR Leaderboard の多言語トラックは欧州 5 言語）. 読み上げ（FLEURS）では Whisper large-v3 / turbo, Cohere Transcribe 2.0, Qwen3-ASR が上位. 自由発話（CSJ）で公開されている数値は「Whisper large-v3 が 16〜18%, CSJ 系データで学習した研究モデルが 3〜5%」で, ドメイン適応の余地が非常に大きいことを示している.

### Cited Findings
- Open ASR Leaderboard は多言語トラックと長尺トラックを追加済みだが, 多言語トラックは 5 言語のみ（2026年3月版論文によれば独・仏・伊・西・葡, 後半は検索要約経由）. 日本語の言及なし. 60 超のモデル, 18 組織, 11 データセット — [HF blog](https://huggingface.co/blog/open-asr-leaderboard), [arXiv:2510.06961](https://arxiv.org/abs/2510.06961v2)
- FLEURS ja（読み上げ, 650 件）の同一条件比較: large-v3 4.49 / turbo 4.81 / Parakeet ja 5.94 / Kotoba v2.2 6.92 / ReazonSpeech K2 v2 9.40（Normalized CER %）— [DevelopersIO (2026-09-01)](https://dev.classmethod.jp/articles/japanese-asr-l40s-fleurs-benchmark/)
- Qwen3-ASR の論文付録の日本語スコア（指標は明記されていないが文字ベース言語は CER の規則）: Fleurs-ja 1.7B 5.20 / 0.6B 8.33, CommonVoice-ja 1.7B 11.64 / 0.6B 14.96, MLC-SLM-ja 1.7B 11.80 / 0.6B 14.74（API 専用の Flash-1208 は 3.09 / 9.31 / 9.74）— [arXiv:2601.21337](https://arxiv.org/html/2601.21337)
- Cohere Transcribe 2.0 の FLEURS 日本語 CER は 2.28（自己申告）— [HF: CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- CSJ（自由発話・講演）: Whisper large-v3 16.5〜18.4%, OWSM 系 20〜30%, Whale 5.1 / 4.2 / 3.4%（eval1〜3）（検索要約経由. アブストラクトで eval3 3.4% は確認済）— [arXiv:2506.01439](https://arxiv.org/abs/2506.01439)
- 方言（COJADS）では Whisper の CER 中央値が 0.578. 方言データのみで学習した CTC-RNN が約 35 時間のデータでこの水準に達した — [ANLP 2026 C1-7](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/C1-7.pdf)
- 日本語特化を謳う新モデルの自己申告 CER（例: 6.12%, 1.86%）を第三者再現まで保留すべきとする記事がある（検索要約のみ, 未精査）— [tech-insider](https://tech-insider.org/haas-ja-v1-0-japanese-asr-6-12-percent-cer-open-model-2026/), [innovatopia](https://innovatopia.jp/tech-economy/tech-economynews/115664/)
- Artificial Analysis がオープンウェイト STT の誤り率比較を公開している（二次まとめで存在のみ確認）— [scrapbox まとめ](https://scrapbox.io/tomiokario/ASR)

### Inferences
- **読み上げ日本語**で現時点の有力オープンモデル（推定順位. 出典間で条件が違うので確定ではない）: Cohere Transcribe 2.0 ≳ Whisper large-v3 ≈ Qwen3-ASR-1.7B ≈ large-v3-turbo > Parakeet ja > kotoba-whisper > ReazonSpeech v2.
- **自由発話日本語**については, 信頼できる横並びの公開比較が存在しない. つまり「どれが一番強いか」は自分の録音で測るしかなく, 評価セット（自分の声, 自由発話, 書き起こし方針を固定）を最初に作ることが開発の前提になる.
- CSJ での 16〜18% → 3〜5% という差, COJADS での「35 時間で Whisper 並み」という結果は, 汎用モデルをゼロショットで使うより, 対象ドメインのデータで適応する効果が支配的であることを示す. 個人の声への適応という方針自体は筋が良い. 必要データ量の目安（数時間〜数十時間）は別途調査が必要.
- 評価時は「Raw CER と Normalized CER を両方出す」「micro average」「フィラーの扱いを明示」という DevelopersIO 記事の作法が参考になる.

### Gaps
- 日本語専用の公開リーダーボード（継続更新されるもの）は見つからなかった.
- CEJC（日本語日常会話コーパス）での最新モデル比較は見つからなかった.
- ReazonSpeech 公式の評価数値（JSUT / CV8 / TEDxJP-10K）はグラフ画像のみで取得できなかった.
- Open ASR Leaderboard 自体（HF Space）は直接確認していない. 2026 年後半に日本語が追加された可能性は否定できない.
- Cohere Transcribe 2.0, Qwen3-ASR の日本語自由発話での第三者評価は見つからなかった.

---

## 5. 音声 + LLM モデル（Qwen 系, Voxtral, Phi-4-multimodal ほか）と音声→LLM の接続方法

### Takeaway
現在の主流は「音声エンコーダ → アダプタ（プロジェクタ）で時間方向に圧縮 → テキスト LLM の埋め込み空間へ連続ベクトルとして入力」という構成で, フレームレートは 12.5Hz が事実上の標準になりつつある. 日本語対応が明記されたオープンモデルは Qwen3-ASR, Voxtral（2026 年版）, Phi-4-multimodal.

### Cited Findings
- サーベイによる 3 分類: (1) 純粋音声 LM（GSLM, AudioLM, TWIST）, (2) 音声+テキスト LM（SpiRit-LM, Moshi, Mini-Omni）, (3) 音声対応テキスト LM = テキスト LLM + 音声エンコーダ（SALMONN, Qwen-Audio）. (3) は連続特徴を使うことが多く, (1)(2) は離散トークンを使うことが多い — [arXiv:2504.08528](https://arxiv.org/html/2504.08528v1)
- アダプタの種類: 線形層 / 語彙拡張（離散トークン向け）, ストライド付き CNN やプーリング（系列短縮）, MLP / ボトルネック, CTC 圧縮（重複ラベル統合と blank 除去）, Q-Former（固定個数の学習クエリによる cross-attention）— [arXiv:2504.08528](https://arxiv.org/html/2504.08528v1)
- Qwen3-ASR（2026-01）: 1.7B と 0.6B. エンコーダ AuT は独立に事前学習した AED 型 ASR モデルのエンコーダで, 128 次元 Fbank を 8 倍ダウンサンプルして 12.5Hz. 約 300M（1.7B 版）/ 約 180M（0.6B 版）. AuT の事前学習は約 4,000 万時間の擬似ラベルデータ（中英中心）. プロジェクタ経由で Qwen3 LLM に接続. 学習は AuT 事前学習 → Omni 事前学習 → ASR の SFT → 強化学習（GSPO）の 4 段階. 30 言語（日本語含む）+ 中国語方言 22. 動的アテンション窓（1〜8 秒）でストリーミングとオフラインを同一モデルで対応. システムプロンプトでのコンテキストバイアス（用語の事前提示）に対応. Apache-2.0. 別途 Qwen3-ForcedAligner-0.6B（11 言語）— [arXiv:2601.21337](https://arxiv.org/html/2601.21337)
- Voxtral（2025-07 版）: Whisper large-v3 ベースの音声エンコーダ（50Hz 出力, 30 秒チャンク）→ MLP アダプタで 4 倍ダウンサンプル（12.5Hz）→ LLM デコーダ（Mini = Ministral 3B, 計約 4.7B. Small = Mistral Small 3.1 24B, 計約 24.3B）. 学習は事前学習 → SFT → 選好アライメント（DPO）. 32K コンテキストで最長 40 分. Apache-2.0. この版の評価言語に日本語は含まれない — [arXiv:2507.13264](https://arxiv.org/html/2507.13264v1)
- Voxtral Transcribe 2（2026-02）は 13 言語で日本語を含む. リアルタイム版（Voxtral Mini 4B Realtime 2602）は Apache-2.0 でオープンウェイト, 遅延 200ms 未満（検索要約のみ）— [mistral.ai](https://mistral.ai/news/voxtral-transcribe-2), [@IT](https://atmarkit.itmedia.co.jp/ait/spv/2603/09/news037.html)
- Mistral は 2026-10-20 付で Voxtral 3 ファミリーのリリースノートを出しており, Voxtral Mini Transcribe 3 は 50 以上の言語, 話者分離, コンテキストバイアスに対応（検索要約のみ. 原典ページは 404 で取得不可, オープンウェイトかどうか未確認）— [Mistral docs](https://docs.mistral.ai/resources/release-note/2026-10-20-voxtral-3-audio-family-release)
- Phi-4-multimodal-instruct: Conformer 音声エンコーダ + プロジェクタ + 凍結したベース LLM に, 音声用 LoRA（約 460M）を追加する Mixture-of-LoRAs 構成. 音声入力は英・中・独・仏・伊・日・西・葡の 8 言語. MIT（検索要約経由）— [arXiv:2503.01743](https://arxiv.org/html/2503.01743v1), [HF: microsoft/Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
- Open ASR Leaderboard の英語上位に Canary-Qwen-2.5B, Granite-Speech-3.3-8B, Phi-4-Multimodal-Instruct が挙げられていた（2025-11 時点）— [HF blog](https://huggingface.co/blog/open-asr-leaderboard)
- Moshi は Mimi コーデック（離散トークン）と, テキストトークンと音声トークンを自己回帰でモデル化する RQ-Transformer から成る. J-Moshi は日本語初の公開全二重音声対話モデルで, Mimi を凍結し RQ-Transformer だけを日本語対話データで学習, テキストトークナイザは日本語 SentencePiece に差し替え — [arXiv:2506.02979](https://arxiv.org/html/2506.02979v1)
- Whisper エンコーダ + プロジェクタ + Gemma3 / Qwen2.5 という構成で日本語を含む多言語 SpeechLLM を比較した研究がある（検索結果で存在のみ確認）— [arXiv:2506.13596](https://arxiv.org/html/2506.13596v1)
- 個人ベンチ（2026-04, IT ドメイン音声）では kotoba-whisper と Granite は誤りが多く非推奨, Qwen3-ASR 1.7B が CER 最良, Voxtral-mini は英語語彙の保持が良い — [scrapbox まとめ](https://scrapbox.io/tomiokario/ASR)

### Inferences
- 「自然言語モデルの潜在空間への写像が必要になるか」という問いへの答え: **音声理解（LLM に音声を入力する）へ進むなら必要**で, その標準解は「エンコーダ出力を MLP 等で 12.5Hz 程度に圧縮し, LLM の入力埋め込み次元へ射影する」こと. エンコーダと LLM は凍結または LoRA, アダプタだけ学習という段階的学習が一般的. ASR だけなら不要（Whisper のデコーダが担う）.
- Voxtral が Whisper large-v3 エンコーダをそのまま使っている事実は, 「Whisper を自分の声に適応 → そのエンコーダを後で LLM に接続する」という段階的な道筋が技術的に自然であることを示す. ただし Whisper をファインチューニングするとエンコーダ表現が変わるため, 既存の Voxtral 等のアダプタとは互換でなくなる（自前でアダプタを学習する前提になる）.
- コンテキストバイアス（Qwen3-ASR, Voxtral 3）は個人用途（固有名詞, 専門用語）に直結する機能で, Whisper の `initial_prompt` より強力な可能性がある.
- 12.5Hz（80ms/フレーム）への収束は, LLM の系列長とのバランスによるもの. Whisper エンコーダの 50Hz をそのまま LLM に入れるのは非効率.

### Gaps
- 既有知識（未再検証）: Qwen-Audio / Qwen2-Audio（Whisper large-v3 エンコーダ + Qwen LLM. [arXiv:2311.07919](https://arxiv.org/abs/2311.07919), [arXiv:2407.10759](https://arxiv.org/abs/2407.10759)）, Qwen2.5-Omni / Qwen3-Omni（Thinker-Talker 構成, 音声出力も可能）, SALMONN（Whisper + BEATs の 2 エンコーダを窓単位 Q-Former で Vicuna に接続. [arXiv:2310.13289](https://arxiv.org/abs/2310.13289)）, SeamlessM4T v2（w2v-BERT 2.0 エンコーダ + テキストデコーダ + ユニットデコーダ, 翻訳主目的, CC-BY-NC. [arXiv:2308.11596](https://arxiv.org/abs/2308.11596)）, Canary-Qwen-2.5B（FastConformer + Qwen3-1.7B を LoRA で接続, SALM 構成）, Granite Speech（Conformer CTC エンコーダ + Q-Former + Granite LLM, Apache-2.0. 日本語は 3.3 以降の一部版で対応したと記憶するが未確認）, Gemma 3n（USM 系音声エンコーダを内蔵, 音声 1 秒あたり約 6 トークン強）, Kyutai STT（Mimi トークン入力の遅延ストリーム型デコーダのみモデル, 英仏中心で日本語非対応と記憶）.
- Qwen3-ASR のプロジェクタの具体的構造は論文ページからは読み取れなかった.
- Qwen3-Omni のオープンウェイト状況, Phi-4-multimodal の日本語 ASR 数値, Granite Speech 4 系と Gemma 3n の日本語精度は確認できなかった.
- Voxtral 3 の重み公開有無とライセンスは未確認（リリースノートが 404）.
- 2026 年のサーベイ論文は取得できず, 参照したサーベイは 2025 年 4 月版が最新.

---

## 6. ニューラル音声コーデックと離散音声トークンの役割

### Takeaway
離散トークンは主に「LLM に音声を生成させる」ための技術で, 認識・理解側では連続特徴が主流. 「意味（音韻）トークン」は内容を, 「音響（コーデック）トークン」は声質・音質を担い, Mimi のように両者を 1 つのコーデックに統合する流れがある. ASR だけが目的ならコーデックは必須ではない.

### Cited Findings
- 音韻的トークン（SSL や ASR 特徴の量子化）は言語内容を捉え話者情報を減らすため, 理解タスクや音声翻訳に向く. 「semantic（意味）」という呼び名は実態（音韻寄り）に対して誤解を招くと指摘されている — [arXiv:2504.08528](https://arxiv.org/html/2504.08528v1)
- コーデックトークン（残差ベクトル量子化 RVQ）は音響の細部と話者性を保持し, 高忠実度の生成に重要. 階層型モデルは音韻トークン → コーデックトークンの順に粗から密へ生成する — [arXiv:2504.08528](https://arxiv.org/html/2504.08528v1)
- 音声対応テキスト LM（理解側）は連続特徴を使うことが多く, 離散トークンは音声+テキスト LM や純粋音声 LM（生成側）で使われる傾向 — [arXiv:2504.08528](https://arxiv.org/html/2504.08528v1)
- Mimi: 24kHz 音声を 12.5Hz・約 1.1kbps の表現に圧縮するストリーミング対応コーデック（フレームあたり約 80ms）. 意味情報と音響情報を 1 つのトークン列に統合 — [HF: kyutai/mimi](https://huggingface.co/kyutai/mimi)
- Mimi は追加学習なしで日本語音声をある程度エンコード・再合成できたため, J-Moshi では Mimi を凍結した — [arXiv:2506.02979](https://arxiv.org/html/2506.02979v1)
- 離散音声トークンの総説として, 音響/意味の分類と再構成・声質変換での比較, 課題（分離, 可変フレームレート）を扱うものがある（検索要約のみ）— [arXiv:2502.06490](https://arxiv.org/html/2502.06490v2), [arXiv:2506.10274](https://arxiv.org/pdf/2506.10274)
- 2026 年の高精度 ASR（Qwen3-ASR, Voxtral, Cohere Transcribe）はいずれもメルスペクトログラム / Fbank → 連続エンコーダ出力を使っており, 離散コーデックトークンを入力にしていない — [arXiv:2601.21337](https://arxiv.org/html/2601.21337), [arXiv:2507.13264](https://arxiv.org/html/2507.13264v1), [HF: CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)

### Inferences
- このプロジェクトの段階（ASR → 音声理解）では, コーデックは当面スコープ外でよい. 必要になるのは「モデルに音声で喋らせる」「音声 LM を作る」段階.
- ただし「学習した音声表現」を扱うなら, 連続表現を k-means 等で離散化した音韻トークンは, 表現の中身を調べる道具（何が符号化されているかの分析）として有用.

### Gaps
- 既有知識（未再検証）: EnCodec（RVQ, 24kHz で 75Hz, コードは MIT だが重みは CC-BY-NC. [arXiv:2210.13438](https://arxiv.org/abs/2210.13438)）, DAC（改良 RVQGAN, MIT. [arXiv:2306.06546](https://arxiv.org/abs/2306.06546)）, SpeechTokenizer（RVQ 第 1 層に HuBERT を蒸留し意味と音響を分離. [arXiv:2308.16692](https://arxiv.org/abs/2308.16692)）, Mimi の意味蒸留は WavLM から（[arXiv:2410.00037](https://arxiv.org/abs/2410.00037)）, WavTokenizer（単一量子化器で 40 / 75 トークン毎秒. [arXiv:2408.16532](https://arxiv.org/abs/2408.16532)）.
- コーデックトークンを入力にした ASR の日本語精度に関する情報は見つからなかった.
- 2026 年の新しいコーデック（低フレームレート化, 単一コードブック化の最新動向）は調査できていない.

---

## 7. ライセンスと Apple Silicon での実行可否（主要モデル一覧）

### Takeaway
Whisper 系は Apple Silicon 上の実行手段が最も豊富で, 2026 年時点では mlx-audio が Whisper / Qwen3-ASR / Voxtral / Cohere Transcribe まで対応を広げている. 日本語対応かつ商用可のライセンスという条件では, Whisper（MIT）, kotoba-whisper・ReazonSpeech・Qwen3-ASR・Cohere Transcribe・Voxtral（Apache-2.0）, Parakeet ja（CC-BY-4.0）が該当する.

### Cited Findings

| モデル | ライセンス | 日本語 | Apple Silicon での実行（確認できたもの） | 出典 |
|---|---|---|---|---|
| Whisper large-v3 / turbo | MIT | 対応 | mlx-audio（`mlx-community/whisper-large-v3-turbo-asr-fp16`） | [HF](https://huggingface.co/openai/whisper-large-v3-turbo), [mlx-audio](https://github.com/Blaizzy/mlx-audio) |
| kotoba-whisper v2.0 / v2.2 | Apache-2.0 | 専用 | whisper.cpp 用 ggml 重みと faster-whisper 用重みを公式提供 | [HF](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0) |
| Parakeet TDT-CTC 0.6B ja | CC-BY-4.0 | 専用 | 未確認（mlx-audio の表にあるのは v2 英語 / v3 欧州 25 言語） | [HF](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja), [mlx-audio docs](https://blaizzy.github.io/mlx-audio/models/) |
| ReazonSpeech v2（nemo / k2 / espnet） | Apache-2.0（コーパスは CDLA-Sharing-1.0, 情報解析目的限定） | 専用 | k2 版は sherpa-onnx で動作（記事は CUDA での実行. Mac での実行は未確認） | [Reazon](https://research.reazon.jp/projects/ReazonSpeech/), [DevelopersIO](https://dev.classmethod.jp/articles/japanese-asr-l40s-fleurs-benchmark/) |
| Qwen3-ASR 0.6B / 1.7B | Apache-2.0 | 対応 | mlx-audio（`mlx-community/Qwen3-ASR-1.7B-8bit`） | [arXiv](https://arxiv.org/abs/2601.21337), [mlx-audio](https://github.com/Blaizzy/mlx-audio) |
| Cohere Transcribe 03-2026 / 2.0 / 2.0 Nano | Apache-2.0（gated） | 対応 | mlx-audio, GGUF（transcribe.cpp, CrispASR, llama.cpp）, transformers.js | [HF 03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026), [HF 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) |
| Voxtral Mini 3B（2507）/ Mini 4B Realtime（2602） | Apache-2.0 | 2507 は評価言語に含まれず, 2602 は対応 | mlx-audio（`mlx-community/Voxtral-Mini-3B-2507-bf16`, Realtime は 4bit 版推奨） | [arXiv](https://arxiv.org/html/2507.13264v1), [mistral.ai](https://mistral.ai/news/voxtral-transcribe-2), [mlx-audio](https://github.com/Blaizzy/mlx-audio) |
| Phi-4-multimodal-instruct | MIT | 対応（8 言語の 1 つ） | ONNX 版（音声経路のみ抽出）が存在. Mac での実行は未確認 | [HF](https://huggingface.co/microsoft/Phi-4-multimodal-instruct), [ONNX 版](https://huggingface.co/OpenVoiceOS/phi-4-multimodal-asr-onnx) |
| Moonshine tiny-ja / base-ja | Moonshine AI Community License（GGUF ページ記載）. 論文は「寛容な OSS ライセンス」と記載で食い違いあり | 専用 | GGUF 版あり. mlx-audio の Swift 版が Moonshine を列挙 | [HF GGUF](https://huggingface.co/cstr/moonshine-base-ja-GGUF), [arXiv](https://arxiv.org/abs/2509.02523), [mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift) |
| rinna japanese-hubert / Reazon japanese-wav2vec2 / kushinada-hubert | Apache-2.0（kushinada は gated） | 専用 | PyTorch モデル（Transformers で読み込み）. MPS での動作は未確認 | [rinna](https://huggingface.co/rinna/japanese-hubert-base), [Reazon](https://huggingface.co/reazon-research/japanese-wav2vec2-large), [kushinada](https://huggingface.co/imprt/kushinada-hubert-large) |
| Mimi | 未確認 | 追加学習なしで日本語をある程度再合成可能 | 未確認 | [HF](https://huggingface.co/kyutai/mimi), [arXiv](https://arxiv.org/html/2506.02979v1) |

- mlx-audio は Swift 版もあり, Cohere Transcribe, Canary, Moonshine を列挙している（検索要約のみ）— [mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift)
- MLX 上で音声モデルをファインチューニングするためのツール（mlx-tune の Audio Fine-Tuning）が存在する（検索結果で存在のみ確認, 内容未精査）— [mlx-tune docs](https://arahim3.github.io/mlx-tune/audio.html)
- OpenAI の Whisper 重みのライセンスについて, 二次情報では MIT と Apache-2.0 の両方の記述が混在していたが, 公式モデルカードは MIT — [HF: openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)

### Inferences
- **推論**は Mac ローカルでほぼすべての候補が動く見込み. 一方, **学習（ファインチューニング）**は別問題で, Whisper large 系を PyTorch MPS で学習できるか, MLX で学習するか, GPU マシンで学習して Mac で推論するかは未調査の重要な分岐点.
- 「学習は PyTorch（GPU 環境）, 配布・推論は MLX / whisper.cpp（Mac）」という分業が現実的と考える. Whisper はこの変換経路（HF Transformers 形式 → ggml / MLX / CTranslate2）が最も整備されており, ファインチューニング後の重みをそのまま Mac に持ち込める点が, 他モデルにない利点.
- ReazonSpeech コーパスの「情報解析目的限定」は, モデル学習には使えるが音声データの再配布や視聴用途には使えないという意味で, 個人研究での学習利用には支障がないと考える（法的判断ではない）.

### Gaps
- 既有知識（未再検証）: whisper.cpp は Metal と Core ML（エンコーダ）に対応, WhisperKit（argmaxinc, Core ML ネイティブ）, mlx-examples の whisper / mlx-whisper, lightning-whisper-mlx, faster-whisper は Mac では CPU のみ, sherpa-onnx は macOS arm64 対応で Whisper / SenseVoice / ReazonSpeech k2 / Parakeet の ONNX を実行可能, PyTorch MPS は Whisper 推論で動くが一部演算に CPU フォールバックがある. いずれも今回は原典未取得.
- mlx-audio の STT モデル表の原典ページ（docs）は 404 で直接取得できず, 検索要約に依拠した. 対応モデルと推奨リポジトリは README で要再確認.
- Parakeet ja, ReazonSpeech, 日本語 SSL モデルの Apple Silicon での実行実績は確認できなかった.
- Mac 上での Whisper ファインチューニングの実現性（MPS / MLX, 必要メモリ, 所要時間）は本調査の範囲外で未確認.
- 各モデルの Mac 上での実測速度（RTF）とメモリ使用量は見つからなかった（既存ベンチは NVIDIA GPU 上）.

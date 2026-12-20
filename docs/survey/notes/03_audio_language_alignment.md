# 音声表現と言語モデルの接続(audio-language alignment)

調査日: 2026-12-20. 対象は 2026 年 12 月時点の状況.

読み方の約束:

- 「Cited Findings」は, 今回の調査で出典ページを実際に開いて確認した事実.
  URL を付けている.
- 「(検索結果の要約のみ)」と付けた項目は, 検索結果の抜粋で見ただけで,
  本文は開いていない. 数値を使う前に原典の確認が必要.
- 「Inferences」は調査者の推論で, 出典に直接は書かれていない.
- 「Gaps」は確認できなかったこと.

## 1. 接続方式の分類と, それぞれの長所・短所

### Takeaway

音声と LLM のつなぎ方は, サーベイ上は「テキスト経由(カスケード)」
「連続潜在表現を LLM に渡す」「離散音声トークンを LLM に渡す」の 3 系統に
整理されており, 音声を入力としてだけ使う理解タスクには連続表現方式,
音声を出力もするなら離散トークン方式が向くとされる.
ただし「深く統合するほど良い」ことを条件を揃えて示した比較は存在しない,
とサーベイ自身が認めている.

### Cited Findings

- 京都大学のサーベイ(Yang et al., 2025)は統合方式を 3 つに分類する.
  (a) テキストベース: カスケード, LLM によるリスコアリング, 生成的誤り訂正
  (GER). (b) 潜在表現ベース: 音声エンコーダの出力を LLM の埋め込み層を
  通さずに直接入れる. (c) 音声トークンベース: 意味トークン, 音響トークン,
  その両方 — [arXiv 2502.19548](https://arxiv.org/html/2502.19548v2)
- 同サーベイによる各方式の評価.
  テキストベース: LLM 側の適応が最小, 実装が簡単, 解釈可能, 資源が少ない
  場合に向く. 弱点は誤りの伝播, 遅延, 韻律や感情の喪失.
  潜在表現ベース: 誤り伝播と遅延が小さく, 音声が入力だけの場合に最良.
  弱点は一般に音声を生成できないことと, 資源が多く必要なこと.
  音声トークンベース: 音声を生成でき, 音声出力があるなら望ましい.
  弱点は, 意味トークンは主に音素的な情報しか持たず, 音響トークンは意味が
  乏しいこと, 多くが英語中心で非常に大きな音声データに依存すること —
  [arXiv 2502.19548](https://arxiv.org/html/2502.19548v2)
- 同サーベイは「深い統合は誤り伝播と遅延を減らすが, より多くの資源を
  要する」と述べる一方, 統一された比較は存在せず, 表の数値はモデルの規模・
  基盤 LLM・学習データの違いが混ざっていると注記している —
  [arXiv 2502.19548](https://arxiv.org/html/2502.19548v2)
- 別のサーベイ(Peng et al.)は融合方式を 4 つに分ける.
  デコーダ前の整合(コネクタで LLM のテキスト特徴空間に射影. 大半は MLP,
  一部は Q-Former), デコーダ内の整合(cross-attention), トークン写像
  (CTC 予測をプロンプトにする等), トークン空間の拡張(音声トークンを
  語彙に追加) — [arXiv 2410.18908](https://arxiv.org/html/2410.18908v4)
- (1) end-to-end の注意機構型 ASR の代表である Whisper large-v3 に対して,
  LLM 接続型の英語 WER は小差で上回る程度. LibriSpeech test-clean/other で
  Whisper large-v3 は 1.8/3.6, FireRedASR-LLM は 1.73/3.67, SLAM-LLM は
  1.84/3.39, Seed-ASR は 1.6/2.8 —
  [arXiv 2410.18908](https://arxiv.org/html/2410.18908v4)
- (4) 離散トークンの代表例. SpeechGPT は音声を離散表現に変換して LLM に
  入れ, モダリティ適応の事前学習, クロスモーダル指示チューニング,
  chain-of-modality 指示チューニングの 3 段階で学習する. カスケードは
  モダリティ間の知識転移を妨げると主張している —
  [arXiv 2305.11000](https://arxiv.org/abs/2305.11000)
- AudioPaLM は PaLM-2(テキスト)と AudioLM(音声)を 1 つの
  マルチモーダル構成に統合し, テキスト LLM の重みで初期化すると音声処理が
  改善すると報告. 話者性や抑揚などのパラ言語情報を保持すると主張 —
  [arXiv 2306.12925](https://arxiv.org/abs/2306.12925)
- 連続特徴と離散トークンの比較研究は「連続特徴が概して離散トークンを
  上回り, 差の大きさはタスクによる. 離散トークンはデータの小ささと学習
  効率で優れ, 連続特徴は多様な条件での頑健性で優れる」と結論
  (検索結果の要約のみ) —
  [arXiv 2508.17863](https://arxiv.org/html/2508.17863v1);
  [arXiv 2411.08742](https://arxiv.org/html/2411.08742v1)
- (5) 全二重型の代表 Moshi は, テキスト LLM を土台に, ニューラル音声
  コーデックの残差量子化器のトークンとして音声を生成する. 自分と相手の
  音声を並列ストリームとして扱い, 話者交替を明示しない. 音声トークンの前に
  時間整列したテキストトークンを予測する「Inner Monologue」を使う.
  遅延は理論値 160ms, 実測 200ms. 「初のリアルタイム全二重音声 LLM」と
  自称 — [arXiv 2410.00037](https://arxiv.org/abs/2410.00037)
- 入力は連続・出力は離散という混成もある. Liquid AI の
  LFM2.5-Audio-1.5B-JP は, 入力に FastConformer エンコーダ(1.15 億
  パラメータ, canary-180m-flash 由来)の連続特徴を使い, 出力は
  RQ-transformer が Mimi(8 コードブック)の離散トークンを生成する.
  言語モデル部は 12 億パラメータ —
  [Hugging Face](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP)

### Inferences

- 今回の目的(自分の声の要約・質問応答. 音声の出力は不要)に照らすと,
  候補は (2) カスケードと (3) 連続特徴接続の 2 つに絞られる.
  (4) と (5) は音声を生成したい場合の方式で, 必要なデータと計算が桁違いに
  大きい(6 節の J-Moshi の数値を参照).
- (1) の Whisper は「音声から文字へ」の写像を 1 つのモデルで学んでおり,
  内部のデコーダは小さな言語モデルではあるが, 要約や推論の能力は持たない.
  理解タスクには何らかの形で LLM が必要になる.
- 「音声表現をテキスト LLM の潜在空間に写す必要があるのでは」という仮説は,
  (3) を選ぶ場合に限って正しい. (2) を選べば写像は不要で, 文字列が
  インターフェースになる.

### Gaps

- 5 方式を同じ LLM・同じデータで比べた研究は見つからなかった. サーベイも
  存在しないと明記している.
- SpeechGPT と AudioPaLM の学習データ量と計算量は, 要旨しか確認できず
  未取得.

## 2. プロジェクタ/アダプタの設計と, 比較研究の結論

### Takeaway

比較研究の結論はおおむね一致していて, 「コネクタの種類よりも, 音声
エンコーダの選択と学習データの方が効く」. 単純な線形(フレーム連結)や
MLP で十分に強く, 内容依存の圧縮(CTC, CIF)は一貫して劣る.
圧縮率は 12.5Hz 前後までなら精度をほぼ落とさず, 計算量を減らせる.

### Cited Findings

- SLAM-ASR のプロジェクタは「隠れ層 1 つ + ReLU + 回帰層」(隠れ次元
  2048). エンコーダの 50Hz 出力を 5 フレームずつ連結して 10Hz にする.
  学習パラメータは 2,150 万. 著者らは, 時間圧縮や専用プロジェクタなどの
  複雑な設計は不要だと主張 —
  [arXiv 2402.08846](https://arxiv.org/html/2402.08846v1)
- 5 種のアダプタを比べた研究(Verdini et al.). Base(圧縮なし),
  Conv(stride 2 の 1 次元畳み込み 2 層, 4:1), CIF(内容依存),
  CTC(同じ CTC 予測が続くフレームを統合, 内容依存), WLQ-former
  (0.33 秒窓, クエリ 1 個). エンコーダは Whisper large-v3 と
  SeamlessM4T v2-large, LLM は Mistral-7B と Llama-3.1-8B. エンコーダと
  LLM は凍結し, アダプタだけを学習 —
  [arXiv 2409.17044](https://arxiv.org/html/2409.17044v3)
- 同研究の結論. 音声基盤モデルの選択が下流性能に決定的(SeamlessM4T は
  全構成で Whisper を上回る). アダプタの影響は中程度で, エンコーダと LLM
  の組み合わせに依存し「万能の解はない」. Base はほぼ全設定で 1〜2 位.
  内容依存の CIF と CTC は一貫して劣る. LLM の違いは小さい(最良構成同士
  の差は 0.2 未満). 圧縮率と性能の間に明確な傾向はない —
  [arXiv 2409.17044](https://arxiv.org/html/2409.17044v3)
- 同研究の具体値(CoVoST 2). Whisper + Llama では Base が WER 9.02,
  Conv が 9.12. Whisper + Mistral では Base が 10.55, CTC が 14.81 —
  [arXiv 2409.17044](https://arxiv.org/html/2409.17044v3)
- 初期の比較(Yu et al., 2023)は逆の結論. 全結合層, multi-head
  cross-attention, Q-Former を Whisper エンコーダ + Vicuna で比べ,
  Q-Former が 80 トークンで最も低い WER, 線形は約 300 トークンでようやく
  並び, cross-attention はパラメータ最多で WER 最悪. セグメント単位の
  Q-Former は 90 秒音声で相対 17% の WER 削減(検索結果の要約のみ) —
  [arXiv 2309.13963](https://arxiv.org/abs/2309.13963)
- サーベイは「Q-Former > 畳み込みダウンサンプリング > CTC 圧縮」と
  まとめている(Hono et al. 2023, Yu et al. 2024 を引用) —
  [arXiv 2502.19548](https://arxiv.org/html/2502.19548v2);
  ただし上の Verdini et al. は Base(線形)が Q-Former と同等以上とする
  [arXiv 2409.17044](https://arxiv.org/html/2409.17044v3)
- SALMONN の window-level Q-Former は, 17 フレーム(約 0.33 秒)の窓ごとに
  学習可能なクエリ 1 個を使い, 30 秒の音声を 88 トークンにする —
  [arXiv 2310.13289](https://arxiv.org/html/2310.13289v2)
- Granite Speech 3.3 は 2 層の window Q-Former(15 埋め込みのブロックごと
  に 3 クエリ, 5 倍圧縮)を使い, エンコーダ側の 2 倍と合わせて 10Hz で
  LLM に渡す —
  [Hugging Face](https://huggingface.co/ibm-granite/granite-speech-3.3-8b)
- Voxtral は 4 倍に圧縮する MLP アダプタで 12.5Hz. 圧縮率の比較では,
  25Hz と 12.5Hz は ASR の劣化がほぼなく, 6.25Hz は FLEURS フランス語で
  WER が 1% 超悪化. 12.5Hz は 50Hz より Llama QA で約 1.5% 高い —
  [arXiv 2507.13264](https://arxiv.org/html/2507.13264)
- Qwen3-ASR はエンコーダ(AuT)自体が 8 倍ダウンサンプリングして
  12.5Hz を出す —
  [arXiv 2601.21337](https://arxiv.org/html/2601.21337)
- Canary-Qwen-2.5B は線形射影 + LLM への LoRA —
  [Hugging Face](https://huggingface.co/nvidia/canary-qwen-2.5b)
- DiVA は Q-Former を使い, cross-attention の key と value を Whisper の
  デコーダから初期化する —
  [arXiv 2410.02678](https://arxiv.org/html/2410.02678v1)
- 2026 年の設計例 SpeechMapper. プロジェクタは約 2.77 億パラメータで,
  畳み込み + Transformer 6 層 + FF 層のブロック 2 つ. LLM を通さずに,
  LLM の埋め込み層だけを使って事前学習する(4 節参照) —
  [arXiv 2601.20417](https://arxiv.org/html/2601.20417)
- 2026 年には, 音素をインターフェースにする方式とプロジェクタを比べる
  研究や, 多言語プロジェクタの研究も出ている(検索結果の要約のみ) —
  [arXiv 2604.09332](https://arxiv.org/pdf/2604.09332);
  [arXiv 2607.22100](https://arxiv.org/pdf/2607.22100)

### Inferences

- 2023 年の「Q-Former が最良」と 2024 年以降の「線形で十分」は,
  矛盾というより比較条件の違いと読める. 前者はトークン数を強く絞った
  条件での比較で, 後者は圧縮しない Base を含めた比較である.
  計算に余裕があれば線形, 系列長を縮めたければ窓単位の Q-Former か
  畳み込み, という使い分けになる.
- 実運用モデル(Voxtral, Qwen3-ASR, Granite, SLAM-ASR)が揃って
  10〜12.5Hz に落ち着いていることから, これが現時点の事実上の標準と
  見てよい. 30 秒の音声が 300〜375 トークンになる計算.
- 小規模に始めるなら, 最初の一手は「フレーム連結 + 2 層 MLP」で十分で,
  コネクタの設計に凝る優先度は低い.

### Gaps

- Flamingo 型の gated cross-attention を音声で他方式と同条件比較した
  2025〜2026 年の研究は確認できなかった. 確認できたのは 2023 年の
  「cross-attention は最悪」という結果(要約のみ)と, 2026 年に
  cross-attention 融合を採用した 1 システム(5 節)だけ.
- 日本語での接続方式比較は見つからなかった.

## 3. 代表的なシステムで, 何を学習し何を凍結しているか

### Takeaway

研究用の小規模システムは「エンコーダと LLM を凍結し, プロジェクタだけ
(+ LoRA)」を数百〜数千時間で学習する. 製品級のシステムは, エンコーダも
学習し, 数万〜数百万時間と数十〜数百 GPU を使う. LLM 本体を全面的に
学習する例は少なく, LoRA か凍結が主流.

### Cited Findings

下表の数値はすべて, 表の後に挙げた出典ページで確認したもの.

| システム | エンコーダ | コネクタ | LLM | 学習/凍結 | データ量 | 計算量 |
|---|---|---|---|---|---|---|
| SLAM-ASR | HuBERT X-Large(凍結) | 線形+ReLU, 10Hz | Vicuna-7B(凍結) | プロジェクタ 2,150 万のみ | LibriSpeech 960h | 本文の表記が崩れており未確定 |
| SALMONN | Whisper-large-v2 + BEATs(凍結) | window-level Q-Former | Vicuna-13B(凍結)+ LoRA r=8 | Q-Former + LoRA 約 3,300 万(0.24%) | 事前学習 約 4,760h, 指示チューニング 約 4,400h | 未確認 |
| Qwen2-Audio | Whisper-large-v3 初期化 | stride 2 のプーリング(40ms/フレーム) | Qwen-7B | 記述上はエンコーダと LLM の両方が学習対象 | 37 万時間超(DiVA 論文の記載) | 未記載 |
| DiVA | Whisper-large-v3 | Q-Former(Whisper デコーダで初期化) | Llama 3(凍結) | Q-Former ほか | CommonVoice 17 英語 約 3,500h | TPU v4-256 で約 12 時間 |
| Ultravox v0.5 | whisper-large-v3-turbo(微調整) | マルチモーダルアダプタ | Llama 3.2 1B(凍結) | アダプタ + エンコーダ | ASR + 音声翻訳データ(時間数は未記載) | H100 × 8 |
| Voxtral Mini/Small | Whisper large-v3 ベース(6.4 億) | 4 倍圧縮 MLP, 12.5Hz | Ministral 3B / Mistral Small 3.1 24B | 事前学習の最初はアダプタのみ | 未記載 | 未記載 |
| Phi-4-multimodal | 音声エンコーダ + audio projection | 射影 + 音声用 LoRA | Phi-4-Mini | 基盤 LLM は LoRA で拡張 | 音声 230 万時間 | A100-80G × 512 で 28 日(モデル全体) |
| Granite Speech 3.3 8b | Conformer 16 層(CTC 学習) | 2 層 window Q-Former, 10Hz | granite-3.3-8b + LoRA r=64 | エンコーダ, プロジェクタ, LoRA | 約 8.9 万時間(表の合算) | H100 × 32 で 13 日 |
| Canary-Qwen-2.5B | canary-1b-flash の FastConformer | 線形射影 | Qwen3-1.7B(凍結)+ LoRA | エンコーダ, 射影, LoRA | 英語 約 23.45 万時間 | A100 80GB × 32, 9 万ステップ |
| Qwen3-ASR | AuT(3 億 / 1.8 億) | プロジェクタ | Qwen3 1.7B / 0.6B | 4 段階(下記) | AuT 事前学習 約 4,000 万時間 | 未記載 |
| PLaMo-100B 接続(日本語) | Whisper large-v3 | 4 フレーム連結 + 線形 | PLaMo-100B / Swallow-7B | QLoRA(r=12 / r=16)+ アダプタ | 日本語 約 2 万時間 | H100 × 72 / GPU × 8, 1 エポック |

- SLAM-ASR の構成と数値 —
  [arXiv 2402.08846](https://arxiv.org/html/2402.08846v1).
  計算量は HTML 版で「44 GPUs for 44 hours」と表示されるが, 表記崩れの
  可能性が高く, PDF での確認が必要.
- SLAM-LLM の論文(2026 年 1 月)は, 7B 級 LLM でエンコーダと LLM を凍結し
  プロジェクタだけを更新する場合, 音声 1,000 時間・1 エポックが
  A100(80GB)× 4 で約 4 時間と報告 —
  [arXiv 2601.09385](https://arxiv.org/html/2601.09385v1)
- SALMONN の構成, 学習パラメータ数, 3 段階のデータ量 —
  [arXiv 2310.13289](https://arxiv.org/html/2310.13289v2)
- Qwen2-Audio の構成. プロジェクタの記述はなく, 総パラメータは 82 億.
  事前学習, SFT, DPO の 3 段階. 計算量は未記載 —
  [arXiv 2407.10759](https://arxiv.org/html/2407.10759)
- 学習データ量の比較表(SALMONN 約 4,400h・12 タスク, Qwen Audio Chat
  約 5 万 h・31 タスク, Qwen 2 Audio 37 万 h 超, DiVA 約 3,500h)と
  DiVA の学習設定(4,300 ステップ, バッチ 512) —
  [arXiv 2410.02678](https://arxiv.org/html/2410.02678v1)
- Ultravox は「アダプタを学習, Whisper エンコーダを微調整, Llama は
  凍結」. 損失は知識蒸留で, テキスト版 Llama の logits に合わせる.
  ライセンスは MIT —
  [Hugging Face](https://huggingface.co/fixie-ai/ultravox-v0_5-llama-3_2-1b)
- Voxtral の構成と学習段階. 事前学習では「音声の後に書き起こしを続ける」
  パターンと「音声の後に続きのテキストを置く」パターンを半々で混ぜる.
  SFT では Mistral Large が長尺音声の書き起こしから合成した QA・要約・
  翻訳データを使う. 最後に DPO. Apache 2.0 —
  [arXiv 2507.13264](https://arxiv.org/html/2507.13264)
- Phi-4-multimodal の数値. 総パラメータ 56 億, 音声入力は日本語を含む
  8 言語, MIT ライセンス. 韓国語への微調整では, 音声エンコーダと
  プロジェクタの凍結を解いた方が LoRA より良かった(WER 3.54% 対
  7.19%) —
  [Hugging Face](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
- Granite Speech 3.3 の数値. 音声入力は英仏独西葡で, 日本語は翻訳の
  出力側のみ —
  [Hugging Face](https://huggingface.co/ibm-granite/granite-speech-3.3-8b)
- Canary-Qwen-2.5B の数値. 英語のみ, 学習音声は最長 40 秒.
  CC-BY-4.0 —
  [Hugging Face](https://huggingface.co/nvidia/canary-qwen-2.5b)
- Qwen3-ASR の 4 段階. AuT 事前学習(約 4,000 万時間の擬似ラベル),
  Omni 事前学習(3 兆トークン), ASR 用 SFT, GSPO による強化学習
  (約 5 万発話). 30 言語 + 中国語方言 22 種で日本語を含む. Apache 2.0 —
  [arXiv 2601.21337](https://arxiv.org/html/2601.21337)
- PLaMo-100B 接続の構成, データ, 計算量 —
  [arXiv 2408.08027](https://arxiv.org/html/2408.08027v1)
- WavLLM は Whisper(意味)と WavLM(話者性)の二重エンコーダ.
  第 1 段階では LLM, WavLM, Whisper を凍結し, アダプタ(線形層と LoRA)
  だけを学習. 第 2 段階でプロンプト依存の LoRA 重みアダプタを導入
  (検索結果の要約のみ) —
  [arXiv 2404.00656](https://arxiv.org/html/2404.00656v1)
- LTU-AS は Whisper と TLTR を音声エンコーダに使い, Whisper 全体を凍結,
  TLTR と射影層だけを学習(検索結果の要約のみ) —
  [arXiv 2309.14405](https://arxiv.org/pdf/2309.14405v1)
- LoRA の効果. SLAM-ASR の追試では, LLM に LoRA を足すと領域内 WER が
  13.8 → 11.6, 領域外(ContactCenter → LibriSpeech)が 60.4 → 22.5 に
  改善. 収束させるには fp16 から fp32 への変更が必要だった —
  [arXiv 2411.03866](https://arxiv.org/html/2411.03866v2)
- 一方, 小規模データの研究では LoRA(約 138 万パラメータ)は領域内で
  わずかな改善にとどまり, 以降の実験から外された —
  [arXiv 2508.05149](https://arxiv.org/html/2508.05149v1)

### Inferences

- 表は 2 つの層にはっきり分かれる. 「凍結 + プロジェクタ」で千時間前後の
  研究系(SLAM-ASR, SALMONN, DiVA, SpeechMapper)と, エンコーダまで
  学習して数万時間以上を使う製品系(Granite, Canary-Qwen, Phi-4, Qwen).
  個人が再現できるのは前者だけ.
- 製品系が揃ってエンコーダも学習しているのは, 凍結エンコーダでは領域外で
  崩れやすい(5 節)ことへの対処と読める.
- LoRA の効果は, データが少なく領域内評価だけなら小さく, 領域外への
  頑健性では大きい, という形で 2 つの研究は両立する.

### Gaps

- SLAM-ASR の正確な計算量(HTML の表記が崩れている).
- Qwen2-Audio, Voxtral, Qwen3-ASR の計算量は公開されていない.
- WavLLM と LTU-AS のデータ時間数は未取得.
- Ultravox が日本語を含むかは, モデルカードに「42 言語」とあるだけで
  言語名の列挙がなく, 確認できなかった.

## 4. 整合の目的関数 — 「LLM の潜在空間に合わせる」とは具体的に何か

### Takeaway

「LLM の潜在空間に合わせる」には少なくとも 4 つの異なる意味があり,
どこを一致させるかが違う. (a) 出力を合わせる(ASR 型の教師あり学習),
(b) 入力埋め込みを合わせる(埋め込みへの回帰, 最適輸送),
(c) 中間層の表現を合わせる(対照学習), (d) LLM の振る舞いを合わせる
(蒸留). ASR 型の学習だけでは, 音声の埋め込みは LLM のテキスト埋め込みに
似たものにはならない, という観察がある.

### Cited Findings

- (a) ASR 型の教師あり学習. SLAM-ASR は書き起こしトークンに対する
  cross-entropy だけでプロジェクタを学習する —
  [arXiv 2402.08846](https://arxiv.org/html/2402.08846v1)
- (a) の中身の検証. エンコーダと LLM を凍結した SLAM-ASR では,
  音声トークンとテキストトークンの cosine 類似度に弱い単調な対応しか
  現れず, 学習後の音声トークンを最も近い語彙トークンに写すとほぼ意味不明
  になる. LoRA を足すと参照文にずっと近いトークンになる —
  [arXiv 2411.03866](https://arxiv.org/html/2411.03866v2)
- (b) 入力埋め込みへの回帰. SpeechMapper の第 1 段階は, プロジェクタの
  出力を「書き起こしの LLM テキスト埋め込み」に合わせる. 損失は単語を
  重視した MSE と cosine 損失. LLM の順伝播は不要で, 埋め込み層だけを
  使う. 第 2 段階は 1,000 ステップで, cross-entropy と MSE を σ で混ぜる
  (σ = 0.9 で汎用, σ = 0 でタスク特化) —
  [arXiv 2601.20417](https://arxiv.org/html/2601.20417)
- (b) 最適輸送. OTReg は音声埋め込みを輸送元, 書き起こし埋め込みを
  輸送先とする最適輸送問題として整合を定式化し, 輸送計画から正則化損失を
  計算する(検索結果の要約のみ) —
  [arXiv 2508.08131](https://arxiv.org/html/2508.08131v1)
- (c) 対照学習. ASR データの音声とテキストの対に InfoNCE 損失を使い,
  バッチ内の不一致対を負例にする. 埋め込み層だけでなく LLM の複数層
  (5 層おき)の表現に損失をかけると最良. 類似度は系列平均の cosine か,
  Sinkhorn で近似した Wasserstein 距離(長さの違う系列を扱える).
  エンコーダ(HuBERT-large)と LLM(Llama-3.1-8B)は凍結, Q-Former
  (4,250 万)だけを学習. 事前学習データは約 400 時間 —
  [arXiv 2412.15712](https://arxiv.org/html/2412.15712v2)
- 同研究の結果. 微調整データ 10% の条件で, 正規化平均スコアは事前学習なし
  51.13, ASR 事前学習 39.93, 対照(cosine, 全層)67.39, 対照
  (Wasserstein, 全層)84.96. GigaSpeech を足して約 1,400 時間にし
  ASR 損失も併用すると 102.15 で, 専用モデルを上回る. 対照損失と ASR
  損失の併用は有効 —
  [arXiv 2412.15712](https://arxiv.org/html/2412.15712v2)
- (d) 蒸留. DiVA は 2 つの損失を使う. 1 つは書き起こしのテキスト埋め込み
  と末尾 N 個の音声埋め込みの L2 距離(入力側の整合). もう 1 つは,
  同じ発話をテキストで入れたときと音声で入れたときの, 最初の次トークン
  予測における最終隠れ状態の L2 距離(出力側の蒸留). KL を直接計算する
  より安価な代用だと論じている —
  [arXiv 2410.02678](https://arxiv.org/html/2410.02678v1)
- DiVA の損失の切り分け. 蒸留だけだと QA の生成はできるが, 翻訳で正しい
  目的言語になるのは 1.4%(両方使うと 74%)で, テキストの指示を無視して
  音声に返答しがち. 入力整合だけだと生成が支離滅裂になり, 分類は
  でたらめと変わらない —
  [arXiv 2410.02678](https://arxiv.org/html/2410.02678v1)
- Ultravox も知識蒸留で, テキスト版 Llama の logits に合わせる —
  [Hugging Face](https://huggingface.co/fixie-ai/ultravox-v0_5-llama-3_2-1b)
- CLAP 系. CLAP はテキストと音を対照学習で結ぶが, 埋め込みは主に環境音
  と音楽向けで, 発話内容の表現は不十分. GLAP はこれを多言語の発話に拡張
  する(検索結果の要約のみ) —
  [arXiv 2506.11350](https://arxiv.org/html/2506.11350v2)
- 2026 年の分析は, モダリティ間の差の原因を埋め込みの幾何だけでなく
  情報密度の不一致(密なテキストトークンと冗長な音声フレーム)に求めて
  いる(検索結果の要約のみ) —
  [arXiv 2603.01502](https://arxiv.org/html/2603.01502v1)

### Inferences

- ASR 型の学習で起きているのは「LLM のテキスト埋め込み空間への写像」
  ではなく, 「凍結した LLM が正しい文字列を出すような, LLM にとっての
  ソフトプロンプトの学習」に近い. SLAM-ASR の追試で音声トークンが語彙に
  対応しないのはそのため, と解釈できる. この違いが, ASR だけで学習した
  接続が他のタスク(要約, QA)に転移しにくい理由の候補になる.
- 目的が「文字起こし」ではなく「理解」であるなら, (a) だけで学習するより
  (c) や (d) を選ぶ方が筋が良い. どちらも必要なのは ASR 用の対データだけ
  で, 音声の指示データを作らなくてよい点が個人には重要.
- (b) の SpeechMapper 型は, LLM を GPU に載せずに事前学習でき, 音声特徴を
  事前計算できるので, Colab のような制約下と相性が良い.

### Gaps

- SpeechCLIP そのものの出典は今回確認できなかった.
- 対照学習と蒸留を同条件で直接比べた研究は見つからなかった.
- これらの手法を日本語 LLM に適用した結果は見つからなかった.

## 5. エンコーダ + プロジェクタ + LLM の ASR は, Whisper 型より良いのか

### Takeaway

条件付きで「はい」. 大量のデータで学習した製品級の LLM 接続型は,
英語のリーダーボードで Whisper large-v3 を上回る. しかし小規模に作った
ものは, 学習した領域の中でだけ Whisper を上回り, 領域外・雑音・長尺で
大きく崩れる. 同じデータ量で全体を微調整した Whisper には及ばないという
報告もある.

### Cited Findings

精度(領域内):

- SLAM-ASR は LibriSpeech test-clean/other で 1.94/3.81. Whisper-large-v2
  は 2.7/5.2 —
  [arXiv 2402.08846](https://arxiv.org/html/2402.08846v1)
- Voxtral Small 対 Whisper large-v3. LibriSpeech clean 1.53 対 1.84,
  SwitchBoard 11.09 対 13.14, Earnings-22(10 分)12.48 対 13.07 —
  [arXiv 2507.13264](https://arxiv.org/html/2507.13264)
- Qwen2-Audio 対 Whisper-large-v3. Common Voice 15 の英語 8.6 対 9.3,
  中国語 6.9 対 12.8. ただし Qwen2-Audio は Common Voice 15 について
  ゼロショットではない —
  [arXiv 2407.10759](https://arxiv.org/html/2407.10759)
- Qwen3-ASR-1.7B 対 Whisper-large-v3. CommonVoice 9.18 対 10.77,
  MLC-SLM 12.74 対 15.68 と上回るが, Fleurs の 30 言語平均では 12.60 対
  8.16 で Whisper の方が良い —
  [arXiv 2601.21337](https://arxiv.org/html/2601.21337)
- Canary-Qwen-2.5B は Open ASR リーダーボードの平均 WER 5.63,
  RTFx 418 —
  [Hugging Face](https://huggingface.co/nvidia/canary-qwen-2.5b)
- Phi-4-multimodal は 2025 年 3 月 4 日時点で同リーダーボード 1 位
  (WER 6.14%) —
  [Hugging Face](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
- 日本語. PLaMo-100B 接続は CommonVoice v8.0 で CER 5.83(Whisper
  large-v3 は 8.55), YODAS で 10.67(Whisper 13.50). ただし日本語約
  2 万時間と H100 × 72 を使っている —
  [arXiv 2408.08027](https://arxiv.org/html/2408.08027v1)

領域外・雑音・長尺での崩れ:

- SLAM-ASR の追試(WavLM-large + Vicuna-7B, 凍結). LibriSpeech で学習
  すると LibriSpeech では CTC ベースラインと同じ 2.6 だが, CallHome で
  100 超(ベースライン 38.5), ContactCenter で 69.7(同 31.8),
  CommonVoice で 51.5(同 26.2). 非常に高い WER は主に挿入誤りで,
  原因は LLM の幻覚 —
  [arXiv 2411.03866](https://arxiv.org/html/2411.03866v2)
- 同追試. 話速を半分にすると WER が約 12% まで悪化(ベースラインは
  安定). 約 30 秒を超える発話では WER がほぼ線形に増える(LLM の文脈長
  が原因ではないと確認済み). babble 雑音では SNR 20dB でも大きく劣化.
  著者らの勧告は, 領域内データで学習して使うこと, 非常に雑音の多い
  データには従来型 ASR を使うこと, LoRA を検討すること —
  [arXiv 2411.03866](https://arxiv.org/html/2411.03866v2)
- 小規模データの研究(Whisper-large-v3-turbo 凍結 + 線形プロジェクタ +
  EuroLLM 1.7B 凍結). イタリア語 200 時間で CommonVoice の WER 6.4% と
  Whisper 単体(7.1%)を上回るが, 領域外の Fleurs では 13.2% で,
  Whisper 単体(5.8%)に大きく負ける —
  [arXiv 2508.05149](https://arxiv.org/html/2508.05149v1)
- INTERSPEECH 2025 MLC-SLM チャレンジ(多言語会話 ASR, 学習データ
  1,500 時間)の報告. Whisper と mHuBERT の両エンコーダを微調整し
  cross-attention 融合を使った LLM ベースのシステムは CER/WER 10.69% で
  上位と同等だが, 「微調整した end-to-end の Whisper には依然として
  及ばない」と著者が明記 —
  [arXiv 2601.01461](https://arxiv.org/abs/2601.01461)
- 低資源言語(タイ語, ベトナム語, アラビア語, ウェールズ語, 各 64〜
  204 時間)では, LLM ベース ASR が素の Whisper と LoRA 微調整した
  Whisper の両方を平均 WER で上回ったという報告もある
  (検索結果の要約のみ) —
  [arXiv 2412.00721](https://arxiv.org/pdf/2412.00721)

幻覚・頑健性・長尺・遅延:

- Canary-Qwen-2.5B のモデルカードは幻覚の頑健性を MUSAN(非音声)で
  測り, 1 分あたり 138.1 文字と報告. 雑音下の WER は SNR 10dB で 2.41%,
  -5dB で 30.60%. 学習音声は最長 40 秒で, それより長い入力は精度が
  落ちうる —
  [Hugging Face](https://huggingface.co/nvidia/canary-qwen-2.5b)
- 2026 年の研究は, 幻覚が LLM ベース ASR の実運用を制限していると述べ,
  エンコーダと LLM の役割を分離する多段階学習で緩和できると主張
  (要旨のみ確認) —
  [arXiv 2604.08003](https://arxiv.org/abs/2604.08003)
- 長尺. Voxtral は 30 秒チャンクごとにエンコードして連結し, 32K の文脈で
  約 40 分まで. Qwen3-ASR は 1 回の推論で最長 1,200 秒. Phi-4-multimodal
  は一般タスクで約 40 秒, 要約で最長 30 分を推奨 —
  [arXiv 2507.13264](https://arxiv.org/html/2507.13264);
  [arXiv 2601.21337](https://arxiv.org/html/2601.21337);
  [Hugging Face](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
- 遅延. Qwen3-ASR-0.6B は同時接続 1 で最初のトークンまで平均 92ms,
  同時接続 128 で RTF 0.064. ストリーミング(2 秒チャンク)では平均
  誤り率が 1.7B で 2.69 → 3.33 に悪化 —
  [arXiv 2601.21337](https://arxiv.org/html/2601.21337)

既知の失敗の型:

- LLM の休眠. 「学習時に見なかったプロンプトに LLM が前向きに応答
  しない」. SALMONN のタスク過適合, 注意が音声トークンにほぼ集中する
  不均衡, 「なぜ音声大規模モデルは元の知能を失うのか」という問題が
  挙げられている. ただし根拠は少数のプロンプトと注意の可視化で,
  定量的ではない —
  [arXiv 2410.18908](https://arxiv.org/html/2410.18908v4)
- タスク過適合の定量例. SALMONN は ASR や字幕付けのような決定的で単純な
  出力のタスクに偏って学習するため, 未学習タスクの指示を無視して ASR の
  ように答える. activation tuning の前後で, 音声質問応答の指示追従率は
  0.29 → 0.98, 物語生成は 0.00 → 1.00 —
  [arXiv 2310.13289](https://arxiv.org/html/2310.13289v2)
- 指示の無視. HeySquad の 50 応答を手で確認した結果, Qwen Audio は 30%,
  SALMONN は 8%, Qwen 2 Audio は 4% でプロンプトを無視 —
  [arXiv 2410.02678](https://arxiv.org/html/2410.02678v1)
- プロンプトへの過敏さ. SLAM-ASR は, プロンプトなしで 3.19/6.97,
  短いプロンプトで 2.58/6.47, ライブラリから無作為に選ぶと 5.90/10.02 —
  [arXiv 2402.08846](https://arxiv.org/html/2402.08846v1)
- エンコーダを凍結しない方が悪いこともある. TinyLLaMA-Chat との組み合わせ
  で, 凍結は 4.33/8.62, エンコーダも学習すると 12.79/22.83 —
  [arXiv 2402.08846](https://arxiv.org/html/2402.08846v1)
- LLM の能力が音声側に引き継がれない例. Canary-Qwen の ASR モードは
  推論などの LLM 固有の能力を保持せず, LLM モードは生の音声ではなく
  書き起こしに対してだけ働く. Granite Speech も 2 回呼び出しの設計 —
  [Hugging Face](https://huggingface.co/nvidia/canary-qwen-2.5b);
  [Hugging Face](https://huggingface.co/ibm-granite/granite-speech-3.3-8b)
- 音声入力とテキスト入力の推論能力の差. VERA(ICLR 2026)は 12 の音声
  システムで, 競技数学においてテキストモデル 74.8% に対し音声版 6.1% と
  報告. カスケードでもテキスト同等には届かない(検索結果の要約のみ) —
  [ICLR 2026](https://iclr.cc/virtual/2026/10014621)

カスケードとの比較(理解タスク):

- SpeechIQ(2025). 同じ基盤同士の比較で, Whisper-v2 + Qwen-7B 対
  Qwen2-Audio-7B は WER 11.8 対 20.0, QA 正解率 91.7 対 83.9.
  Whisper-v2 + Vicuna-13B 対 SALMONN-13B は QA 正解率 87.3 対 60.3.
  総合スコアも GER 付きカスケードが最高(108.64). 著者らは「設計が
  悪いとマルチモーダル学習が基盤モデルの推論能力を損なう」という仮説を
  述べるが, 実験で切り分けてはいない —
  [arXiv 2507.19361](https://arxiv.org/html/2507.19361v1)
- SpeechMapper のタスク特化モデルは, 音声 QA でパイプライン(カスケード)
  と同等 — [arXiv 2601.20417](https://arxiv.org/html/2601.20417)
- 2026 年の「カスケード等価仮説」は, テキストだけで解けるタスクでは
  音声 LLM は同じ LLM を使うカスケードと振る舞いが区別できないはずだと
  論じ, 基盤 LLM の違いが方式の差を見かけ上大きくしていると指摘
  (検索結果の要約のみ) —
  [arXiv 2602.17598](https://arxiv.org/html/2602.17598v2)
- 日本語のカスケード寄りの手法. Whisper-Large-v3 の出力を LLM で誤り
  訂正(GER)すると, CER が 12.91% から 7.77% に下がったという報告
  (検索結果の要約のみ) —
  [arXiv 2408.16180](https://arxiv.org/pdf/2408.16180)

### Inferences

- 「接続型は Whisper より良い」という主張の多くは, 数万時間以上で
  エンコーダまで学習した製品級モデルについてのもの. 個人の規模で作る
  接続型は, 文字起こし精度で Whisper を置き換える目的には向かない.
- 一方, 対象が「自分の声・自分の話題」という狭い領域に固定されるなら,
  領域内でしか強くないという弱点は相対的に小さくなる. ただし評価は必ず
  領域外(別の録音環境, 別の話題)でも行うべき.
- 要約と質問応答が目的で, 内容(言葉)だけで解けるなら, 現時点の証拠は
  カスケードが強い基準線であることを示している. 接続型を作る意義は,
  言葉に現れない情報(声の調子, 言いよどみ, 強調)を使いたい場合か,
  接続そのものを研究したい場合に生じる.
- したがって, まずカスケード(Whisper → 日本語 LLM)を基準線として
  作って測り, その上で接続型がそれを上回るかを問う, という順序が
  判断を誤りにくい.

### Gaps

- 日本語の長尺・自然発話で, 接続型と Whisper を比べた研究は見つからな
  かった.
- Whisper の幻覚率と LLM 接続型の幻覚率を同じ指標で直接比べた研究は
  確認できなかった. 関連しそうな 2026 年の論文
  ([arXiv 2609.04404](https://arxiv.org/pdf/2609.04404))は題名を見た
  だけで未読.
- 音声要約についてカスケードと接続型を直接比べた 2026 年の研究は
  見つからなかった.
- Open ASR リーダーボードの 2026 年 12 月時点の順位は確認していない.

## 6. 個人・小規模研究室にとっての最小構成

### Takeaway

文献上の下限は「エンコーダと LLM を凍結し, プロジェクタ(約 1,700 万〜
4,000 万パラメータ)だけを, 100〜1,000 時間の音声で, GPU 1 枚で学習」.
約 200 時間で領域内なら Whisper 単体に並ぶが, 領域外では大きく負ける.
10 時間程度しかなければ, 他言語で事前学習したプロジェクタからの転移が
効く.

### Cited Findings

- Fong et al.(Interspeech 2025). Whisper-large-v3-turbo(凍結)+
  線形プロジェクタ(約 1,731 万, 5 倍ダウンサンプリング)+ EuroLLM 1.7B
  (凍結). GPU は NVIDIA L40S 1 枚, バッチサイズ 4, 6 エポック.
  発話は計算上の制約で 20 秒未満に制限 —
  [arXiv 2508.05149](https://arxiv.org/html/2508.05149v1)
- 同研究のデータ量と WER(CommonVoice イタリア語). 10h で 14.0%,
  20h で 11.4%, 50h で 9.2%, 100h で 7.6%, 200h で 6.4%, 252h で 6.1%.
  Whisper-large-v3-turbo 単体は 7.1%. つまり 100h では届かず, 200h で
  上回る —
  [arXiv 2508.05149](https://arxiv.org/html/2508.05149v1)
- 同研究の転移の効果. 10h しかない場合, 英語で事前学習したプロジェクタ
  から始めると 14.0% → 9.8%, スペイン語からだと 8.6%. 領域外(Fleurs)
  でも 35.2% → 17.1%. 200h あると効果はほぼ消える(6.4% 対 6.6%) —
  [arXiv 2508.05149](https://arxiv.org/html/2508.05149v1)
- 同研究では LLM の選択で差が出た. Salamandra 2B は全データ量で
  EuroLLM 1.7B より悪い(200h で 7.7%) —
  [arXiv 2508.05149](https://arxiv.org/html/2508.05149v1)
- 計算量の目安. 7B 級 LLM, プロジェクタのみ更新, 音声 1,000 時間・
  1 エポックで, A100(80GB)× 4 で約 4 時間 —
  [arXiv 2601.09385](https://arxiv.org/html/2601.09385v1)
- SpeechMapper. 第 1 段階は V100-32GB × 4 で約 4 日(200 万ステップ,
  LibriSpeech 960h, LLM の順伝播なし, 音声特徴は事前計算). 第 2 段階は
  A100-80GB 1 枚で 1,000 ステップ・約 1.5 時間(8〜9B の LLM).
  比較対象の IWSLT25 最良システムは A100-80GB × 2 で約 5 日 —
  [arXiv 2601.20417](https://arxiv.org/html/2601.20417)
- 対照学習による事前学習は約 400 時間の対データで, Q-Former
  (4,250 万)のみを学習 —
  [arXiv 2412.15712](https://arxiv.org/html/2412.15712v2)
- DiVA は約 3,500 時間の ASR データだけで, 37 万時間超で学習した
  Qwen 2 Audio に対し利用者調査で 72% の勝率. ただし TPU v4-256 で
  約 12 時間, バッチ 512 —
  [arXiv 2410.02678](https://arxiv.org/html/2410.02678v1)
- SLAM-ASR の観察. 能力は約 1 エポック(約 1.2 万ステップ)の中で突然
  現れる. 強いエンコーダほど早く, 小さい LLM ほど早いが最終性能は低い.
  LLM 別の WER(Whisper-large-v2 エンコーダ)は Vicuna-7B 2.58/6.47,
  Phi-2 3.88/7.19, TinyLLaMA 4.39/8.22. チャット用に調整された LLM の
  方が良い —
  [arXiv 2402.08846](https://arxiv.org/html/2402.08846v1)
- 小データでの LoRA. 低資源言語では r=16 が過適合したため r=8, α=16 に
  下げたという報告(検索結果の要約のみ) —
  [arXiv 2603.27981](https://arxiv.org/pdf/2603.27981)
- 比較のための上限側. 日本語の全二重対話モデル J-Moshi は, 約 6 万時間の
  事前学習に V100 32GB × 128 を使い, 微調整に 344 時間のステレオ対話を
  使った(検索結果の要約のみ) —
  [arXiv 2506.02979](https://arxiv.org/html/2506.02979v1)

### Inferences

- SLAM-LLM の数値(1,000 時間で A100 × 4 × 4 時間 = 16 GPU 時間)を
  単純に按分すると, 200 時間・1 エポックは A100 1 枚で 3 時間強,
  6 エポックで 20 時間弱. Colab の A100 で数回のセッションに収まる規模.
  ただしこれは 7B 級 LLM の場合の線形換算で, 実測ではない.
- Colab の T4(16GB)では 7B 級 LLM を半精度で載せると余裕がほぼない.
  1〜2B 級の LLM(Fong et al. は 1.7B を 48GB の L40S で使用)を選ぶか,
  音声特徴を事前計算してエンコーダを GPU に載せない, SpeechMapper 型で
  LLM も載せない, といった工夫が現実的.
- Apple Silicon Mac は, 学習よりも「音声特徴の事前計算」「推論と評価」
  「小さな実験の動作確認」に使うのが妥当. Mac 上での接続学習の実績は
  今回の文献では確認できていない.
- 「自分の声で数百時間」を集めるのは非現実的なので, 公開の日本語コーパス
  (ReazonSpeech, CommonVoice, YODAS など. PLaMo の研究が使用)で
  プロジェクタを学習し, 自分の声は評価と少量の適応に使う, という分担に
  なる. 自分の声が 10 時間規模でも, 事前学習済みプロジェクタからの転移が
  効くという結果がその根拠になる.
- 最小構成の候補を 1 つ挙げるなら, 「Whisper エンコーダ(凍結)+
  フレーム連結 MLP + 1〜2B 級の日本語が得意な LLM(凍結), 日本語
  200〜1,000 時間, 損失は ASR + 蒸留または対照」. ただし日本語での
  成立は未検証.

### Gaps

- Fong et al. の学習時間は報告されていない.
- 上の数値はすべてイタリア語, 英語などのもので, 日本語で「何時間あれば
  Whisper に並ぶか」を示す研究は見つからなかった.
- T4 や Apple Silicon(MPS, MLX)でこの種の学習を行った報告は
  見つからなかった.
- 話者 1 人に適応する場合の必要データ量を示す研究は見つからなかった.

## 7. 日本語に関する研究とモデル

### Takeaway

日本語で「エンコーダ + アダプタ + 日本語 LLM」を扱った公開研究は少なく,
確認できた範囲では PLaMo-100B 接続(2024)と Sarashina ベースの
SpeechLLM(2026)が中心. 2026 年には日本語対応のオープンな音声モデルが
複数出ているが, 日本語の音声理解を測る確立したベンチマークは見当たらない.

### Cited Findings

- Preferred Networks 系の研究(2024). Whisper large-v3 のエンコーダを,
  4 フレーム連結 + バイアスなしの線形層で PLaMo-100B に接続し, QLoRA で
  学習. Swallow-7B でも実験. 日本語データは ReazonSpeech の一部
  (約 18,868h), YODAS 日本語(約 1,137h), CommonVoice v16.1
  (約 13h) —
  [arXiv 2408.08027](https://arxiv.org/html/2408.08027v1)
- 同研究の結果. CER は CommonVoice v8.0 で 5.83(Whisper 8.55),
  v16.1 で 13.30(同 15.24), YODAS で 10.67(同 13.50). プロンプトに
  キーワードを入れると YODAS の CER が 10.67 → 9.48, キーワード誤り率が
  52.74 → 10.45 に下がり, 同音異義語と固有名詞が改善 —
  [arXiv 2408.08027](https://arxiv.org/html/2408.08027v1)
- 同研究の限界. ReazonSpeech の書き起こしの雑音で脱落誤りが起きる.
  英語は Whisper に劣る(LibriSpeech で 3.63 対 2.95). 学習は
  1 エポックのみ. PLaMo の Swallow-7B に対する改善は, 規模の差から
  期待されるより小さい —
  [arXiv 2408.08027](https://arxiv.org/html/2408.08027v1)
- 2026 年 3 月の研究. SpeechLLM は書き言葉調の出力を引き継ぐため,
  音声合成に向かない. 日本語では丁寧表現, 終助詞, 構文の複雑さで話し
  言葉と書き言葉の差が大きく, 問題が深刻になる. 選好に基づく整合
  (DPO)で改善し, ELYZA-tasks-100 から作った SpokenElyza という
  ベンチマークを導入 —
  [arXiv 2603.12565](https://arxiv.org/abs/2603.12565).
  基盤 LLM が Sarashina-7B であること, sbintuitions の Hugging Face に
  voicebench-ja があることは検索結果の要約のみ.
- LFM2.5-Audio-1.5B-JP の日本語 ASR(CER). CommonVoice 8 で 4.42,
  JSUT Basic 5000 で 8.07, ReazonSpeech の検証外テストで 24.24.
  同ページの比較では, ReazonSpeech は reazonspeech-nemo-v2 が 11.2,
  whisper-large-v3 が 14.9 で, 専用モデルの方が良い. 評価には Elyza,
  spoken_Elyza, M-ifeval を使う VoiceBench 形式が使われている.
  ライセンスは LFM Open License v1.0 —
  [Hugging Face](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP)
- Qwen3-ASR の日本語(誤り率). Fleurs で 0.6B が 8.33, 1.7B が 5.20.
  CommonVoice で 14.96 / 11.64. MLC-SLM で 14.74 / 11.80. 同じ表に
  Whisper-large-v3 の日本語の値はない. Apache 2.0 —
  [arXiv 2601.21337](https://arxiv.org/html/2601.21337)
- Phi-4-multimodal は音声入力の対応言語に日本語を含む. MIT —
  [Hugging Face](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
- Granite Speech 3.3 は日本語の音声入力に対応しない(英→日翻訳の出力
  のみ) —
  [Hugging Face](https://huggingface.co/ibm-granite/granite-speech-3.3-8b)
- Canary-Qwen-2.5B は英語のみ —
  [Hugging Face](https://huggingface.co/nvidia/canary-qwen-2.5b)
- Voxtral の論文には日本語の結果がない —
  [arXiv 2507.13264](https://arxiv.org/html/2507.13264)
- DiVA は音声翻訳で中国語と日本語が最も弱い. Llama 3 のラテン文字出力
  への偏りが引き継がれるため —
  [arXiv 2410.02678](https://arxiv.org/html/2410.02678v1)
- NII・LLM-jp が 2026 年 2 月に, 商用利用可能な同時双方向の日本語音声
  対話モデル LLM-jp-Moshi-v1 を公開(検索結果の要約のみ) —
  [NII ニュースリリース](https://www.nii.ac.jp/news/upload/nii_newsrelease_20260225.pdf);
  [プロジェクトページ](https://llm-jp.github.io/llm-jp-moshi)
- 名古屋大学の J-Moshi(Interspeech 2025)は J-CHAT 約 6 万時間で
  事前学習(検索結果の要約のみ) —
  [arXiv 2506.02979](https://arxiv.org/html/2506.02979v1)
- 2026 年 10 月公開の日本語 ASR モデル Haas-ja-v1.0(Apache 2.0)は,
  モデルカード上で評価したオープンモデル中の最高精度を主張
  (検索結果の要約のみ. 二次報道) —
  [GIGAZINE](https://gigazine.net/news/20261102-haas-ja-v1-asr/)
- 2026 年 12 月の論文で, Qwen2-Audio のエンコーダは日本語で失敗しやすい
  という評価が出ている(検索結果の要約のみ) —
  [arXiv 2612.14317](https://arxiv.org/pdf/2612.14317)

### Inferences

- 日本語で「凍結エンコーダ + プロジェクタ + 日本語 LLM」を小規模に
  試した公開研究が見当たらないので, この構成が日本語でどの程度のデータで
  成立するかは, 自分で確かめる価値のある未解決の問いになっている.
- PLaMo の研究が示すキーワードプロンプトの効果は, 個人用途で特に有用.
  自分がよく使う固有名詞や専門語をプロンプトで与えられるのは, Whisper
  単体にはない LLM 接続型の利点になる.
- 日本語特有の論点として, (1) 同音異義語と表記ゆれ(漢字・かなの選択)
  が評価指標の CER を不安定にすること, (2) 話し言葉と書き言葉の差,
  (3) 英語中心 LLM の出力の偏り, の 3 つを設計時に意識する必要がある.
- 既製モデルを基準線に使うなら, 日本語に対応しライセンスが緩いのは
  Qwen3-ASR(Apache 2.0)と Phi-4-multimodal(MIT). 日本語非対応の
  Granite Speech と Canary-Qwen は対象外.

### Gaps

- 日本語の音声理解(音声 QA, 音声要約, 意図理解)を測る確立した
  ベンチマークは今回見つからなかった. 検索した「JSLUE」や日本語版
  Dynamic-SUPERB は確認できなかった.
- SpokenElyza と voicebench-ja の公開状況と中身は未確認.
- LLM-jp-Moshi-v1 と Haas-ja-v1.0 の一次情報(モデルカード, 論文)は
  開いていない.
- 言語処理学会 2026 年次大会に関連発表がある可能性
  ([Q4-12](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/Q4-12.pdf))
  があるが未読.
- 日本語の自然発話(言いよどみ, フィラー)に対する接続型モデルの挙動を
  調べた研究は見つからなかった.

## 8. パラ言語情報(話者, 感情, 韻律)はコネクタを通して残るのか

### Takeaway

2026 年の分析では, パラ言語情報はエンコーダの上位層にもコネクタの出力
にもかなり残っているが, LLM がそれを使わない. 失われるのは情報そのもの
ではなく利用で, 原因は構造よりも ASR 中心の学習目的にあるとされる.

### Cited Findings

- 層ごとのプロービング研究(2026 年 9 月, Expresso データ, 7 種の
  話し方, 偶然水準 14.3%). 話し方の線形プローブ精度は音声エンコーダの
  上位 3 分の 1 で最大になり, Qwen2-Audio で約 82%, Qwen2.5-Omni で
  約 84%, Whisper-large-v2 は最終層で約 83% —
  [arXiv 2609.00727](https://huggingface.co/papers/2609.00727.md)
- 同研究. プロジェクタでは表現の幾何(CKA)が大きく変わる(Qwen2-Audio
  で約 0.95 → 0.60)が, プローブ精度は約 78〜81% を保つ. つまり
  プロジェクタは情報を消さずに形を変えている —
  [arXiv 2609.00727](https://huggingface.co/papers/2609.00727.md)
- 同研究. それでも出力での口調の認識精度は Qwen2-Audio で 19.7%,
  Qwen2.5-Omni で 53.7%. 内容に引きずられる度合い(漏洩率)は
  Qwen2-Audio 97.7%, Qwen2.5-Omni 27.2%. 両者のエンコーダはほぼ同じ
  なので, 差は構造ではなく学習目的(音声生成の目的があるかどうか)に
  よると著者は解釈 —
  [arXiv 2609.00727](https://huggingface.co/papers/2609.00727.md)
- 同研究の勧告. 指示チューニング時に話し方を予測する補助目的を足す.
  線形プロジェクタだけの修正には頼らない(勾配反転を試しても漏洩率は
  0.977 → 0.979 でほぼ不変). 注意点として, 話者 4 人, 時間方向の
  平均プーリング, テキスト出力のみの評価 —
  [arXiv 2609.00727](https://huggingface.co/papers/2609.00727.md)
- 対照学習による整合はパラ言語情報を目立って消さない. 話者属性の分類は
  HuBERT + 線形ヘッドと同程度. 性別を考慮した翻訳(MuST-SHE)の性別
  正解率は, 対照学習モデル約 78%, ASR 事前学習約 74%, カスケード
  約 72% —
  [arXiv 2412.15712](https://arxiv.org/html/2412.15712v2)
- DiVA は感情認識(MELD, IEMOCAP)で基準モデルを有意に上回る.
  Qwen Audio は入力の 90% 超で「悲しみ」と答えた. ただし著者は,
  データセット中のテキスト上の手がかりが結果に混ざっている可能性を
  認めている. 皮肉の認識はどのモデルも偶然水準を有意に超えない —
  [arXiv 2410.02678](https://arxiv.org/html/2410.02678v1)
- CP-Bench(実環境の YouTube 音声による, 内容と声の手がかりを統合する
  推論). 直接パラ言語を問う質問(DP, 長尺)は Gemini Flash 2.0 が
  60.28, MERaLiON が 60.80, Qwen2-Audio が 62.29 に対し, Whisper
  large-v3 + Gemma2 9B のカスケードは 33.30. 文脈込みの質問(CP)では
  もう一方のカスケードが 56.23 で Qwen2-Audio の 50.89 を上回る.
  カスケードは書き起こしから感情をある程度復元できるが, 性別や話者数は
  音声に触れないので苦手 —
  [arXiv 2509.16589](https://arxiv.org/html/2509.16589v2)
- SD-Eval は感情, 訛り, 年齢, 背景音の 4 観点で対話理解を測る.
  7,303 発話(8.76 時間). パラ言語・環境情報を条件に与えたモデルが
  そうでないモデルを上回る —
  [arXiv 2406.13340](https://arxiv.org/abs/2406.13340)
- WavLLM は話者性のために WavLM を別エンコーダとして加え, SALMONN は
  音響イベント用に BEATs を加える(WavLLM は検索結果の要約のみ) —
  [arXiv 2404.00656](https://arxiv.org/html/2404.00656v1);
  [arXiv 2310.13289](https://arxiv.org/html/2310.13289v2)
- 2026 年の他の分析も同じ方向を指す. パラ言語の手がかりはエンコーダ
  深層とエンコーダ・LLM の境界で劣化しうるうえ, 音声トークンに残って
  いても LLM が無視することが多い. プローブがモデル自身の出力を大きく
  上回る「利用の差」がある. Whisper を再構成型の表現に替えても感情認識
  は改善しなかった(いずれも検索結果の要約のみ) —
  [ICML 2026 スライド](https://icml.cc/media/icml-2026/Slides/60946.pdf);
  [arXiv 2609.05871](https://arxiv.org/pdf/2609.05871)
- 言語情報とパラ言語情報を別々のアダプタで扱う設計も提案されている
  (検索結果の要約のみ) —
  [arXiv 2508.08095](https://arxiv.org/html/2508.08095v1)

### Inferences

- 「Whisper のエンコーダは ASR 用に学習したのでパラ言語情報が消えて
  いる」という直感は, 少なくとも話し方については当たらない. 最終層でも
  線形プローブで 8 割以上読める. 問題は下流がそれを使うように学習されて
  いないことにある.
- したがって, 声の調子まで使いたいなら, コネクタの構造を変えるより,
  学習目的に話し方の予測や, 同じ内容・違う話し方の対比を足す方が
  効く見込みが高い.
- ASR の損失だけでプロジェクタを学習すると, LLM は内容だけを使うように
  なる. これは 5 節の「カスケードと区別がつかなくなる」という議論と
  整合する. パラ言語を使わないなら接続型の利点は小さい.
- 話者 1 人という設定では, 話者識別は不要で, 自分の感情や強調,
  言いよどみの検出が関心の中心になる. これは公開ベンチマークの対象
  (多数話者, 演技音声)とずれるので, 自前の評価が要る.

### Gaps

- 上記のプロービングは英語の演技音声(Expresso)で, 日本語や自然発話
  での検証は見つからなかった.
- 中心的な出典(arXiv 2609.00727)は査読前のプレプリントで, Hugging
  Face の論文ページ経由で読んだ.
- Dynamic-SUPERB と AIR-Bench の, パラ言語タスクに限った最新の数値は
  取得していない.

## 9. ASR を超えた音声理解の評価ベンチマーク

### Takeaway

英語と中国語には多数のベンチマークがあるが, どのモデルも全般に強くは
なく, 採点を LLM に任せるものが多い. 日本語には対応するものがほぼなく,
テキストのベンチマークを音声化した派生(SpokenElyza)がある程度.

### Cited Findings

- Dynamic-SUPERB Phase-2. 指示に従う汎用音声モデル向けの, 開かれた
  拡張型ベンチマーク. コミュニティ提供の 125 タスクを加えて計 180.
  初代は分類のみで, Phase-2 で回帰と系列生成が加わり, 音声・音楽・
  環境音を扱う. 結論は「全般に良いモデルはない」. 英語 ASR は
  SALMONN-13B, 感情認識は Qwen2-Audio-7B-Instruct が最良 —
  [arXiv 2411.05361](https://arxiv.org/abs/2411.05361)
- AIR-Bench のチャット課題は GPT-4 が 0〜10 で採点する. Qwen2-Audio は
  Speech 7.18, Sound 6.99, Music 6.79, Mixed 6.77. Gemini-1.5-pro は
  Speech 6.97 —
  [arXiv 2407.10759](https://arxiv.org/html/2407.10759)
- SD-Eval は感情・訛り・年齢・背景音の 4 観点. LLM による採点は BLEU や
  ROUGE より人間の判断と相関が高い —
  [arXiv 2406.13340](https://arxiv.org/abs/2406.13340)
- CP-Bench は内容だけ(C), 直接パラ言語(DP), 文脈込みパラ言語(CP)
  の 3 区分. 長尺 1,567 問(30〜60 秒の 479 クリップ)と短尺 1,180 問.
  LLaMA-3-70B が 0〜5 で採点 —
  [arXiv 2509.16589](https://arxiv.org/html/2509.16589v2)
- SpeechIQ は Bloom の分類に沿って 3 段階で測る. 記憶(WER), 理解
  (ASR 由来の入力と正解の入力での LLM 隠れ状態の類似度), 応用
  (多肢選択 QA). カスケードと end-to-end を同じ尺度に載せられる —
  [arXiv 2507.19361](https://arxiv.org/html/2507.19361v1)
- 音声 QA のデータセットとして HeySquad, SDQA(DiVA が使用),
  SpokenSQuAD, LibriSQA(SpeechMapper が使用)がある —
  [arXiv 2410.02678](https://arxiv.org/html/2410.02678v1);
  [arXiv 2601.20417](https://arxiv.org/html/2601.20417)
- Voxtral は Llama QA, OpenBookQA のほか, MMLU, TriviaQA, GSM8k を
  音声化したもの, MMAU, 内部の AU Bench で評価. Voxtral Small は
  GPT-4o mini Audio に 7 課題中 3 課題で勝つ(OpenBookQA 88.4 対
  83.7 など). 知識・雑学の音声理解ベンチマーク 3 つを新たに公開 —
  [arXiv 2507.13264](https://arxiv.org/html/2507.13264)
- Ultravox のモデルカードは Big Bench Audio の値を載せている
  (v0.5 の 1B 版で 39.14) —
  [Hugging Face](https://huggingface.co/fixie-ai/ultravox-v0_5-llama-3_2-1b)
- WER/CER は LLM の出力を不当に罰する(書式の変更, 自動補完, 復号の
  ループ)ため, SpeechMapper の著者は QA の評価に LLM による正誤判定を
  併用している —
  [arXiv 2601.20417](https://arxiv.org/html/2601.20417)
- Phi-4-multimodal は音声要約ができる最初のオープンモデルを自称し,
  GPT-4o に近いと述べる一方, 音声 QA では Gemini-1.5-Flash や
  GPT-4o-realtime-preview との差を認めている —
  [Hugging Face](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
- MMSU(大規模マルチタスクの音声理解・推論ベンチマーク), MMAU
  (多肢選択で対象を拡大), VERA(音声での推論能力. ICLR 2026)が
  ある(いずれも検索結果の要約のみ) —
  [arXiv 2506.04779](https://arxiv.org/pdf/2506.04779);
  [ICLR 2026](https://iclr.cc/virtual/2026/10014621)
- 日本語では SpokenElyza(ELYZA-tasks-100 由来, 母語話者の専門家が
  聴取で検証)が提案されている —
  [arXiv 2603.12565](https://arxiv.org/abs/2603.12565)

### Inferences

- 自分の声の要約・質問応答という目的に直接使える既製のベンチマークは
  ない. 評価は自作する必要がある. SpeechIQ の 3 段階の枠組み(WER,
  理解の類似度, QA 正解率)は, カスケードと接続型を同じ物差しで比べ
  られるので, 枠組みとして借りやすい.
- 評価を作るときは, 同じ内容について「正解の書き起こしを LLM に入れた
  場合」を上限として必ず測るとよい. 音声入力がテキスト入力にどれだけ
  届かないか(モダリティの差)が, 最も解釈しやすい指標になる.
- 要約や QA の採点は LLM に頼ることになるが, 採点者 1 つへの依存は
  CP-Bench 自身が限界として挙げている. 少数でも人手の確認を併用する
  のが安全.

### Gaps

- AIR-Bench, MMAU, MMSU, VoiceBench の原論文は開いておらず, 規模や
  課題の詳細は未確認.
- 音声要約に特化したベンチマーク, 特に日本語のものは見つからなかった.
- 2026 年 12 月時点の各ベンチマークの最新順位は確認していない.

## 調査全体の注意

- 確認できた最新の一次情報は, 2026 年 9 月のプレプリント
  (arXiv 2609.00727)と, 2026 年 1〜3 月の論文(Qwen3-ASR,
  SpeechMapper, SLAM-LLM, 日本語 SpeechLLM). 2026 年後半の主要モデルの
  更新(Voxtral, Ultravox, Granite Speech, Phi の後継版など)は
  調べ切れておらず, 3 節の表は各モデルの「確認した版」の情報である.
  確認した版は, Ultravox v0.5, Granite Speech 3.3, Voxtral の初版論文
  (2025 年 7 月), Phi-4-multimodal, Canary-Qwen-2.5B.
- 多くの出典は査読前のプレプリントかモデルカードで, 数値は発表者の
  自己申告.
- 出典ページの内容は要約ツール経由で読んでおり, 表の数値は原典での
  再確認を勧める. 特に SLAM-ASR の計算量は表記が崩れていた.

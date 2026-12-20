# 計算資源の制約: Apple Silicon Mac と Google Colab で音声モデルをどこまで扱えるか

調査日: 2026-12-20.

読み方の約束:

- 「Cited Findings」は, 今回の調査で出典ページを実際に開いて確認した内容だけを書いている. 出典が一次情報でない場合はその旨を添えた.
- 「Inferences」は調査者の推論や, 出典を開いて確認していない一般知識である. 数値の見積もりはすべてここに置いた.
- 「Gaps」は確認できなかったこと. 料金と GPU の提供状況は変わりやすいので, 使う直前に公式画面で確認する必要がある.
- 調査を実行したマシンは Apple M4, ユニファイドメモリ 32 GB だった(`sysctl` の出力で確認). 以下の見積もりはこの構成を前提にしている.

## 1. Apple Silicon での推論: 実装ごとの速度とメモリ, エンコーダ隠れ状態の取り出しやすさ

### Takeaway

M4 では large-v3-turbo の推論はどの主要実装でも実用的な速さで動き, mlx-whisper が whisper.cpp より 1.2〜2 倍ほど速いという報告が複数ある. ただし tiny から large-v3 までを同一条件で測った実時間比(RTF)の表は見つからず, モデルサイズ別の RTF は自分の Mac で測るのが確実である.

### Cited Findings

- M4(24 GB)の MacBook Pro で同じ短い発話を書き起こした平均所要時間: mlx-whisper(large-v3-turbo, 量子化なし)1.02 秒, insanely-fast-whisper(large-v3-turbo, MPS, float16)1.13 秒, whisper.cpp(large-v3-turbo-q5_0, Core ML 有効, 4 スレッド)1.23 秒, lightning-whisper-mlx(large)1.82 秒, WhisperKit(large-v3)2.22 秒, whisper-mps(large)5.37 秒, faster-whisper(large-v3-turbo, CPU, int8, 12 スレッド)6.96 秒. 音声の長さと測定日はページに書かれていない. — [anvanvan/mac-whisper-speedtest](https://github.com/anvanvan/mac-whisper-speedtest)
- 同じ表で, Whisper 以外のモデルである Parakeet TDT 0.6B v2 は Core ML 版が 0.19 秒, MLX 版が 0.50 秒で, Whisper 系より速い. — [anvanvan/mac-whisper-speedtest](https://github.com/anvanvan/mac-whisper-speedtest)
- 同じ表で faster-whisper は `device=cpu` で動いている. — [anvanvan/mac-whisper-speedtest](https://github.com/anvanvan/mac-whisper-speedtest)
- 2026 年 1 月の個人ベンチマーク(hyperfine, 10 回)では, 同じ長い音声ファイルに対して whisper.cpp(ggml-large-v3-turbo)が 26.70 秒, mlx_whisper(mlx-community/whisper-large-v3-turbo)が 13.14 秒で, mlx_whisper が 2.03 倍速かった. マシン, 音声の長さ, Core ML の有無はページに書かれていない. — [Bill Mill のブログ](https://notes.billmill.org/dev_blog/2026/01/updated_my_mlx_whisper_vs._whisper.cpp_benchmark.html)
- whisper.cpp の README にあるメモリ使用量: tiny 約 273 MB, base 約 388 MB, small 約 852 MB, medium 約 2.1 GB, large 約 3.9 GB. — [whisper.cpp README](https://github.com/ggml-org/whisper.cpp)
- whisper.cpp のモデルファイルの大きさ: large-v3 が 2.9 GiB, large-v3-q5_0 が 1.1 GiB, large-v3-turbo が 1.5 GiB, large-v3-turbo-q5_0 が 547 MiB. — [whisper.cpp models/README](https://github.com/ggml-org/whisper.cpp/blob/master/models/README.md)
- whisper.cpp は Apple Silicon では Metal により推論全体を GPU で実行する. Core ML を使うとエンコーダを Apple Neural Engine で動かせ, CPU のみの場合の 3 倍以上速いと README は述べる. Core ML 版は初回実行時にモデルのコンパイルで遅くなる. — [whisper.cpp README](https://github.com/ggml-org/whisper.cpp)
- whisper.cpp は蒸留モデルに必要なチャンク方式の書き起こしを実装しておらず, 蒸留モデルは品質が落ちる可能性があると注意している. — [whisper.cpp models/README](https://github.com/ggml-org/whisper.cpp/blob/master/models/README.md)
- OpenAI 公式実装の表: tiny 39M パラメータ・必要 VRAM 約 1 GB・相対速度約 10 倍, base 74M・約 1 GB・約 7 倍, small 244M・約 2 GB・約 4 倍, medium 769M・約 5 GB・約 2 倍, large 1550M・約 10 GB・1 倍, turbo 809M・約 6 GB・約 8 倍. 相対速度は A100 で英語音声を書き起こして測ったもの. — [openai/whisper README](https://github.com/openai/whisper)
- WhisperKit は Swift パッケージで, macOS 14.0 以上と Xcode 16.0 以上が必要. Python のネイティブライブラリはなく, Python からは CLI が立てるローカルサーバー(OpenAI Audio API 互換)経由で使う. ファインチューニングしたモデルは別リポジトリの whisperkittools で Core ML 形式に変換して使う. オープンソース版は MIT ライセンスで, 有料の Argmax Pro SDK が別にある. — [argmaxinc/WhisperKit](https://github.com/argmaxinc/WhisperKit)

### Inferences

- 上の 2 つのベンチマークは音声の長さが不明なので, RTF には換算できない. 順位の目安としてだけ使える.
- M4・32 GB なら, large-v3 でも whisper.cpp の約 3.9 GB, 公式 PyTorch 実装の約 10 GB という数字からみてメモリは十分に足りる.
- エンコーダの隠れ状態を取り出しやすい順は, Hugging Face transformers(PyTorch, MPS または CPU), MLX(mlx-whisper のモデルは Python のモジュールなのでエンコーダを直接呼べる), whisper.cpp や WhisperKit や faster-whisper(推論専用の実行系で, 中間層を取り出す公開 API は想定されていない)と考えられる. transformers の `output_hidden_states=True` で全層の出力が得られることは調査者の既存知識であり, 今回は出典を開いて確認していない.
- したがって, 表現の分析は transformers で行い, 日常の書き起こしは mlx-whisper か whisper.cpp で行う, という使い分けが筋が良い. 分析はエンコーダの順伝播だけなので, MPS でも CPU でも動く.

### Gaps

- tiny から large-v3 までを M シリーズの同一マシンで測った RTF とメモリの表は見つからなかった. whisper.cpp と WhisperKit は独自のベンチマーク表を持つが, 今回は中身を確認できていない.
- sherpa-onnx の Apple Silicon での速度は調べられなかった.
- 日本語音声での速度差(言語による違い)を測った資料は見つからなかった.
- lightning-whisper-mlx が 2026 年時点で保守されているかは確認していない.

## 2. Apple Silicon での学習: PyTorch MPS, MLX, transformers + PEFT

### Takeaway

Mac 上で Whisper を LoRA で学習する道具は存在する(MLX 系のコミュニティ製ライブラリ mlx-tune)が, 学習速度の実測値は公開されておらず, PyTorch MPS は混合精度やメモリ増加に関する不具合報告が残っている. Mac は小さな実験と推論と分析に使い, まとまった学習は Colab に回す前提で計画するのが安全である.

### Cited Findings

- PyTorch 2.15 の MPS ノートは, MPS が `torch.float64` と `torch.complex128` を扱えないことを Metal Shading Language に由来する根本的な制約として説明している. float64 のテンソルを MPS に置こうとすると `TypeError` になり, `PYTORCH_ENABLE_MPS_FALLBACK=1` はこの場合には効かない. — [PyTorch 2.15 MPS notes](https://docs.pytorch.org/docs/2.15/notes/mps.html)
- 同じページは, MPS の利用に macOS 15.0 以上を求めるチェックの例を載せている. 混合精度(autocast)の対応状況, 未対応演算の一覧, ベータか安定版かの位置づけは書かれていない. — [PyTorch 2.15 MPS notes](https://docs.pytorch.org/docs/2.15/notes/mps.html)
- mlx-tune はコミュニティ製(Apple とは無関係)のライブラリで, Whisper の全サイズ(tiny から large-v3)と Distil-Whisper の LoRA ファインチューニングに対応すると文書に書かれている. turbo への言及はない. — [mlx-tune Audio Fine-Tuning](https://arahim.dev/mlx-tune/audio.html)
- mlx-tune の LoRA は既定でエンコーダとデコーダの両方に適用され, `finetune_encoder` と `finetune_decoder` で切り替えられる. Whisper での対象モジュールは query, key, value, out. — [mlx-tune Audio Fine-Tuning](https://arahim.dev/mlx-tune/audio.html)
- mlx-tune の制約: バッチサイズは 1 に固定で, 勾配累積で補う. `datasets` は 4.0.0 未満に固定, FFmpeg が必要. — [mlx-tune Audio Fine-Tuning](https://arahim.dev/mlx-tune/audio.html)
- mlx-tune の文書が示すメモリの目安: Whisper-tiny は約 2 GB, Distil-Whisper-large-v3 は約 6 GB. 16 GB 以上のユニファイドメモリを推奨している. 学習速度の数値は載っていない. — [mlx-tune Audio Fine-Tuning](https://arahim.dev/mlx-tune/audio.html)
- mlx-tune は LoRA アダプタだけの保存, ベースモデルへ統合した保存, Hugging Face の Whisper モデルから MLX 形式への変換(量子化つき, 既定は 4 bit)を備える. — [mlx-tune Audio Fine-Tuning](https://arahim.dev/mlx-tune/audio.html)
- 2024 年 7 月の報告: M2 Ultra(macOS 14.5, PyTorch 2.3.1, transformers 4.42.4)で Hugging Face の Whisper small ファインチューニング手順を再現しようとしたところ, 最初のステップの前に `RuntimeError: Mismatched Tensor types in NNPack convolution` で止まった. 投稿者はデバイスを MPS に移す行をコメントアウトしており, 解決策は投稿内に示されていない. — [Hugging Face Forums](https://discuss.huggingface.co/t/replicating-the-fine-tune-whisper-for-multilingual-asr-with-transformers-on-mps/99159)

### Inferences

- MPS が float64 を扱えない点は, Whisper の学習自体は float32 で完結するので致命的ではない. 影響が出やすいのは前処理や評価指標の計算で, そこは CPU に置けば避けられる.
- 検索の要約では, transformers の Trainer を MPS で回すとメモリが増え続けるという報告や, bf16 が MPS で安定しないという報告が見つかった. ただし該当ページを開いて確認しておらず, 対象も Whisper ではない(テキスト LLM). 未確認情報として扱う.
- M4・32 GB での現実的な線は次のとおりと推測する. Whisper small の LoRA, またはエンコーダを凍結した学習は可能. medium と large-v3-turbo の LoRA はメモリ上は可能だが遅い. large-v3 の全パラメータ更新は Mac では避ける. 根拠は, CUDA で large-v2 の全パラメータ更新に約 24 GB が必要という記述(第 4 節)と, MPS では 8 bit 量子化(bitsandbytes)が使えないという調査者の既存知識である. 後者は今回確認していない.
- mlx-tune はバッチサイズ 1 固定なので, 1 ステップあたりの効率は CUDA のバッチ学習より悪いはずである. 1 時間程度の自分の声で試す分には許容できる可能性が高いが, 実測が必要である.
- ml-explore/mlx-examples の whisper ディレクトリは推論と変換が中心で, 学習スクリプトは含まれないと調査者は理解している. 今回はリポジトリを開いて確認していない.

### Gaps

- 16 / 32 / 64 GB の Mac で Whisper small / medium / large を実際にファインチューニングした所要時間の報告は, 信頼できるものを見つけられなかった.
- 2026 年時点の PyTorch MPS で autocast(float16)が Whisper の学習に使えるか, 確認できる一次資料を見つけられなかった.
- mlx-tune の最新バージョンと公開日, large-v3-turbo での動作は確認できなかった(文書は v0.4.22 までの機能に触れている. PyPI には v0.4.23 がある).
- 上の M2 Ultra の失敗例は 2024 年の古い版のもので, 2026 年の版で同じ問題が残るかは不明である.

## 3. Google Colab の現状(2026 年末)

### Takeaway

Colab は計算ユニット制で, 100 ユニットが約 10 ドル. T4 は 1 時間あたり約 1.2 ユニット(約 0.12 ドル)で無料枠でも使え, L4(22.5 GB)が約 1.7 ユニット, A100(40 GB)が約 5.4 ユニットである. 確認できた最新の実測値は 2026 年 3 月のもので, 12 月時点の公式料金表は取得できなかった.

### Cited Findings

- 2026 年 3 月 10 日に確認された消費レート(1 時間あたりのユニット数, ドル換算, 10 ドルで使える時間): T4(使える VRAM は 15 GB)1.19・0.12 ドル・84 時間 2 分, L4(22.5 GB)1.71・0.17 ドル・58 時間 29 分, A100 40 GB 5.40・0.54 ドル・18 時間 31 分, A100 80 GB 7.52・0.75 ドル・13 時間 18 分, G4(RTX PRO 6000, 約 96 GB)8.71・0.87 ドル・11 時間 29 分. — [Chris McCormick のブログ(2026 年 3 月更新)](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)
- 計算ユニットは 100 ユニットで 10 ドル. まとめ買いの割引はない. — [Chris McCormick のブログ](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)
- T4 は引き続き無料で使える. H100(80 GB)は選択肢に表示されるが, 筆者は割り当てを受けられずレートを確認できていない. V100 は廃止された. A100 の 80 GB 版は GPU 設定の「High RAM」で選ぶ. 料金は多少変動する. — [Chris McCormick のブログ](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)
- 無料枠のノートブックは最長 12 時間で, 実際の長さは空き状況と利用状況による. アイドル時のタイムアウト時間など細かい上限は公表されていない. — [Colab 公式 FAQ](https://research.google.com/colaboratory/faq.html)
- Colab Pro+ は, 計算ユニットが足りていれば最長 24 時間の連続実行に対応する. — [Colab 公式 FAQ](https://research.google.com/colaboratory/faq.html)
- 利用できる GPU の種類は時期によって変わる. 上位の GPU は有料プランで, 空きがある場合に使える. — [Colab 公式 FAQ](https://research.google.com/colaboratory/faq.html)
- 有料ユーザーも計算ユニットの残高がなくなると無料枠の条件に戻る. — [Colab 公式 FAQ](https://research.google.com/colaboratory/faq.html)
- 計算ユニットの残高がない状態では, SSH などの遠隔操作と分散計算ワーカーの実行は制限される. — [Colab 公式 FAQ](https://research.google.com/colaboratory/faq.html)
- バックグラウンド実行は, Google AI プランの上位プランに含まれる追加機能として FAQ に書かれている. — [Colab 公式 FAQ](https://research.google.com/colaboratory/faq.html)
- 2024 年 7 月の利用者の報告では, 無料枠は実際には 3 時間ほどでセッションが切れ, Whisper small の 5000 ステップの学習を終えられなかった. — [Hugging Face Forums](https://discuss.huggingface.co/t/replicating-the-fine-tune-whisper-for-multilingual-asr-with-transformers-on-mps/99159)

### Inferences

- 100 ユニット(約 10 ドル)で T4 なら約 84 時間, L4 なら約 58 時間, A100 40 GB なら約 18 時間使える計算になる. 個人研究で Whisper の LoRA を試す規模なら, 月 10 ドル程度で足りる可能性が高い.
- VRAM あたりの費用では L4 が有利である. T4 の 1.4 倍のレートで 1.5 倍の VRAM が得られ, 世代も新しい. Whisper の学習の主力は L4, 推論や軽い実験は T4, LLM をつなぐ実験は A100 という使い分けが考えられる.
- 無料枠は公式には最長 12 時間だが, 実際に続く時間は保証されない. 学習ではチェックポイントをこまめに外部へ保存し, 途中から再開できる作りにしておく必要がある.

### Gaps

- 公式の料金ページ(colab.research.google.com/signup)はログインが必要で内容を取得できなかった. Pro と Pro+ の現在の月額, 含まれるユニット数, 日本円での価格は確認できていない.
- 検索の要約では, Pro は月 9.99 ドルで 100 ユニット, Pro+ は月 49.99 ドルで 500 ユニット(2024 年の Google の告知)または 600 ユニット(2026 年の第三者サイト)と食い違っていた. いずれもページを開いて確認していない.
- ユニットの有効期限(90 日とする第三者情報がある), Google AI プランに含まれるユニット数は一次情報で確認できていない.
- T4 と L4 のレートは第三者サイト間で少し違う(L4 を 1.94 とする記述がある). Colab の画面に表示される値が正である.
- 2026 年 12 月時点で H100 が実際に割り当てられるか, そのレートは不明である.

## 4. メモリと時間の見積もり: 全パラメータ更新と LoRA

### Takeaway

公開されている実例から言えるのは, Whisper small の全パラメータ更新は Colab の GPU で 8 時間分のデータに対して 5〜10 時間, large-v2 は LoRA と 8 bit 量子化を使えば T4 の 8 GB 以内に収まり, 全パラメータ更新は T4 ではメモリ不足になる, ということである. 1 時間や 10 時間の自分の声での所要時間を直接測った資料はなく, 以下の数字は比例計算による推定である.

### Cited Findings

- Hugging Face の公式ブログの例: whisper-small(244M パラメータ), Common Voice 11.0 ヒンディー語の約 8 時間の学習データ, バッチサイズ 16, 5000 ステップ, 学習率 1e-5, fp16 有効, 勾配チェックポイント有効. 所要時間は GPU によって約 5〜10 時間. WER は 63.5% から 32.0% に下がった. — [Hugging Face: Fine-Tune Whisper](https://huggingface.co/blog/fine-tune-whisper)
- 同じブログは, メモリ不足のときはバッチサイズを半分ずつ下げ, その分だけ勾配累積のステップ数を倍にするよう勧めている. — [Hugging Face: Fine-Tune Whisper](https://huggingface.co/blog/fine-tune-whisper)
- fast-whisper-finetuning の例: whisper-large-v2 を 8 bit で読み込み, LoRA(r=32, alpha=64, 対象は q_proj と v_proj, dropout 0.05)を適用. 学習対象は 1,573 万パラメータで全体の約 1%. T4 でのメモリ使用は 8 GB, 最大バッチサイズは 24. AdaLoRA は 7.9 GB. 全パラメータ更新は T4 でメモリ不足になる. — [Vaibhavs10/fast-whisper-finetuning](https://github.com/Vaibhavs10/fast-whisper-finetuning)
- 同じ資料は, large-v2 の全パラメータ更新には約 24 GB の VRAM が必要で, チェックポイントは約 7 GB, LoRA のチェックポイントは約 60 MB と述べる. 学習時間はデータセットによって約 6〜8 時間としている. — [Vaibhavs10/fast-whisper-finetuning](https://github.com/Vaibhavs10/fast-whisper-finetuning)
- 同じ資料によると, 8 bit 学習では autocast が必要なため, Trainer の `predict_with_generate` が使えず, 評価ループを自前で書いている. また, 凍結したベースモデルが言語を認識し損ねることがあるため, 推論時に言語トークンを強制している. — [Vaibhavs10/fast-whisper-finetuning](https://github.com/Vaibhavs10/fast-whisper-finetuning)
- Hugging Face PEFT には, whisper-large-v2 を 8 bit で読み込んで LoRA を適用する公式の手順書がある. — [PEFT: int8 training for ASR](https://huggingface.co/docs/peft/main/task_guides/int8-asr)
- Whisper のエンコーダを使う場合, 入力を 30 秒に詰め物して揃えないと性能が落ちると SLAM-ASR の論文は報告している. — [SLAM-ASR 論文(arXiv 2402.08846)](https://arxiv.org/html/2402.08846v1)
- SLAM-ASR の論文では, エンコーダを凍結した場合の WER が 4.33 / 8.62, エンコーダも学習した場合が 12.79 / 22.83 で, 凍結したほうが大幅に良かった(Whisper-large-v2 と TinyLLaMA-1.1B-Chat, LibriSpeech). これは LLM につなぐ構成での結果で, Whisper 単体の適応の話ではない. — [SLAM-ASR 論文](https://arxiv.org/html/2402.08846v1)

### Inferences

以下はすべて調査者の比例計算による推定であり, 実測ではない.

- Whisper は発話の長さにかかわらず入力を 30 秒に揃えるので, 1 ステップの計算量はほぼサンプル数で決まり, 音声の合計時間では決まらない. 短い発話が多いデータほど, 音声 1 時間あたりの計算量が増える.
- Hugging Face ブログの例(5000 ステップで 5〜10 時間)から, small・バッチ 16 の 1 ステップは約 3.6〜7.2 秒と逆算できる. 途中の評価の時間を含んだ値なので, 実際の学習だけならもう少し短い.
- 自分の声 1 時間(1 発話 6 秒として約 600 発話)を 5 エポック回すと約 190 ステップで, small の全パラメータ更新なら Colab の GPU で 10〜25 分程度と見積もれる.
- 自分の声 10 時間(約 6000 発話)を 5 エポック回すと約 1900 ステップで, small なら 2〜4 時間程度と見積もれる.
- medium(769M)は small の約 3 倍, large-v3(1550M)は約 6 倍のパラメータを持つ. 計算時間もおおよそその比で増えると見てよい. large-v3-turbo(809M)はデコーダが 4 層に削られているので, 学習時間はエンコーダの大きさが支配し, large-v3 よりやや軽い程度と推測する.
- GPU ごとの現実的な線は次のとおりと推測する. T4(15 GB): small の全パラメータ更新, medium はバッチを絞れば全パラメータ更新, large 系は 8 bit と LoRA. L4(22.5 GB): large-v3-turbo の LoRA を fp16 で, medium の全パラメータ更新を余裕をもって. A100 40 GB: large-v3 の全パラメータ更新.
- エンコーダを凍結すると, エンコーダ側の逆伝播と勾配の保存が不要になり, メモリと時間が大きく減る. ただし話者への適応では音響側(エンコーダ)の調整が効く可能性があり, どちらに LoRA を入れると効くかは比較実験の対象になる.
- 1 時間程度のデータでは, 全パラメータ更新は過学習と元の能力の劣化を起こしやすい. LoRA のほうが安全で, アダプタが約 60 MB と小さいので Mac と Colab の間の受け渡しも楽になる.
- large-v3 と large-v3-turbo の LoRA が T4 で動くことは, large-v2 の結果からの類推である. パラメータ数は large-v2 と large-v3 でほぼ同じなので妥当と考えるが, 直接の報告は確認していない.

### Gaps

- 1 時間 / 10 時間の音声で Whisper を適応させたときの所要時間を直接測った報告は見つからなかった.
- small / medium / large-v3 / large-v3-turbo の全パラメータ更新と LoRA について, ピークメモリを同一条件で並べた表は見つからなかった.
- 勾配チェックポイント, 混合精度, エンコーダ凍結のそれぞれがメモリと時間に与える効果を数値で示した資料は確認できなかった.
- fast-whisper-finetuning は bitsandbytes 0.37 を前提にした古い手順で, 最終更新日は確認できなかった. 2026 年の版でそのまま動くかは不明である.
- 日本語の個人音声に対する適応の実例(必要なデータ量と改善幅)は, この節の調査範囲では見つけていない.

## 5. エンコーダ + プロジェクタ + 小型 LLM を Colab の GPU 1 枚で学習できるか

### Takeaway

プロジェクタだけを学習する構成は, 学習対象が約 2,000 万パラメータと小さく, 1〜3B 級の LLM と組み合わせて GPU 1 枚で学習した論文が複数ある. 計算量の面では Colab の A100 や L4 で手が届く. 壁になるのは計算量よりデータ量で, Whisper 単体に並ぶには 100〜200 時間の学習データが必要と報告されている.

### Cited Findings

- SLAM-ASR は, 既製の音声エンコーダと LLM を凍結し, プロジェクタだけを学習する構成である. プロジェクタは線形層 2 つの間に ReLU を挟んだもので, 最終構成では 2,150 万パラメータ. エンコーダの出力を 5 フレームずつ連結して 50 Hz から 10 Hz に落としている. — [SLAM-ASR 論文(arXiv 2402.08846)](https://arxiv.org/html/2402.08846v1)
- SLAM-ASR の学習設定: LibriSpeech 960 時間, データ拡張なし, AdamW, 最大学習率 1e-4, 最初の 1000 ステップでウォームアップ, 最大 10 万ステップで早期終了あり. バッチサイズは Whisper エンコーダで 4, それ以外で 6. 認識能力は約 1 エポック(約 1.2 万ステップ)で現れる. — [SLAM-ASR 論文](https://arxiv.org/html/2402.08846v1)
- SLAM-ASR の Whisper-large エンコーダと各 LLM の組み合わせの WER(LibriSpeech test-clean / test-other): TinyLLaMA(1.1B)4.39 / 8.22, TinyLLaMA-Chat(1.1B)4.33 / 8.62, Phi-2(2.78B)3.88 / 7.19, LLaMA-2(6.74B)3.01 / 7.15, Vicuna(6.74B)2.58 / 6.47. — [SLAM-ASR 論文](https://arxiv.org/html/2402.08846v1)
- Vicuna-7B と組み合わせたときのエンコーダ別 WER: Whisper-tiny 7.07 / 16.01, base 5.07 / 13.07, small 4.19 / 9.50, medium 2.72 / 6.79, large 2.58 / 6.47. — [SLAM-ASR 論文](https://arxiv.org/html/2402.08846v1)
- 低資源条件を調べた 2025 年の論文は, Whisper-large-v3-turbo のエンコーダ(凍結)と EuroLLM 1.7B または Salamandra 2B(凍結)を, 1,731 万パラメータのプロジェクタでつないだ. 学習は NVIDIA L40S 1 枚, バッチサイズ 4, 学習率 1e-4. — [Speech LLMs in Low-Resource Scenarios(arXiv 2508.05149)](https://arxiv.org/html/2508.05149v1)
- 同じ論文での学習データ量と WER(EuroLLM 1.7B, Common Voice イタリア語 / FLEURS イタリア語): 10 時間で 14.0% / 35.2%, 20 時間で 11.4% / 31.6%, 50 時間で 9.2% / 20.6%, 100 時間で 7.6% / 16.3%, 200 時間で 6.4% / 13.2%. Whisper-large-v3-turbo 単体は 7.1% / 5.8%. — [arXiv 2508.05149](https://arxiv.org/html/2508.05149v1)
- 同じ論文の結論: SLAM-ASR が Whisper 単体に並ぶには少なくとも 100〜200 時間の学習データが必要. 200 時間でも学習に使ったデータセットでは Whisper を上回るが, 別のデータセット(FLEURS)では下回る. 資源の多い言語で事前学習したプロジェクタを使うと, データが少ないときの悪化を抑えられる. — [arXiv 2508.05149](https://arxiv.org/html/2508.05149v1)

### Inferences

- 学習対象が約 2,000 万パラメータで, LLM は凍結して順伝播と逆伝播の通過だけを行うので, 1〜2B 級の LLM なら fp16 で L4(22.5 GB)に収まると推測する. 3〜4B 級は A100 40 GB が無難である. メモリの実測値は確認していない.
- L40S は VRAM 48 GB の GPU で, Colab の A100 40 GB に近い規模である. 上の低資源論文の構成(バッチ 4)は Colab の A100, おそらく L4 でも再現できると考える.
- エンコーダが凍結されているので, エンコーダの出力をあらかじめ計算して保存しておけば, 学習中のエンコーダの順伝播を省ける. 保存量の見積もり: Whisper large 系は 30 秒あたり 1500 フレーム × 1280 次元で, float16 なら 1 クリップ約 3.8 MB. 10 時間で約 4.6 GB, 100 時間で約 46 GB になる. small(768 次元)なら約 6 割で済む. フレームを 5 つ連結して落とすのは保存量を変えないが, 詰め物の部分を切り落として保存すれば実際の発話長に比例して小さくなる. この次元数は調査者の既存知識による.
- 特徴量をキャッシュするとエンコーダ側のデータ拡張(SpecAugment など)は使えなくなる. 上の 2 論文はどちらもキャッシュに触れていないので, 効果は自分で確かめる必要がある.
- 個人の声だけ(1〜10 時間)でプロジェクタを一から学習するのは, 上の結果からみて難しい. 公開されている日本語コーパスでプロジェクタを学習し, その後に自分の声で適応させる順序が現実的である.
- 小型 LLM と組むと, Whisper 単体より認識精度が悪くなる場合がある(1.1B で 4.39, Whisper エンコーダと 7B で 2.58). この構成の目的は認識精度の向上よりも, 音声表現を言語モデルの空間に写す仕組みの理解と, 認識以外のタスクへの拡張に置くのが妥当である.

### Gaps

- SLAM-ASR の論文が述べる学習コスト(GPU の枚数と時間)は, HTML 版の表示が崩れていて(「44 GPUs for 44 hours」と読める), 正確な数字を確認できなかった. 「4 GPU で 4 時間」の可能性が高いが, PDF での確認が必要である. GPU の種類も書かれていない.
- 低資源論文は実際の学習時間と到達ステップ数を報告していない.
- 検索の要約では, Whisper-medium のエンコーダを使った 1 回の学習が H200 1 枚で中央値 15.2 時間という 2026 年の論文(arXiv 2610.20844)が見つかったが, 本文を開いて確認していない.
- 日本語でプロジェクタだけを学習した例と, 0.5B 級の LLM を使った例は見つけていない.
- Colab の T4 や L4 でこの構成を学習したという直接の報告は見つからなかった.

## 6. Mac と Colab の間の作業の流れ

### Takeaway

Hugging Face 形式で学習し, LoRA をベースモデルに統合してから, whisper.cpp(GGML), MLX, CTranslate2 に変換する経路はそれぞれ存在する. 自分の声のデータを Google Drive に置いて Colab からマウントする場合, ノートブック内のあらゆるコードが Drive 全体を読める点に注意が必要である.

### Cited Findings

- Colab に Google Drive をマウントすると, ノートブック内のどのコードも Drive 内のすべてのファイルにアクセスできるようになる. 通常, 新しいランタイムに接続するたびに利用者が手動で許可する必要がある. — [Colab 公式 FAQ](https://research.google.com/colaboratory/faq.html)
- ノートブックを共有しても, 仮想マシンとそこに置いたファイルやライブラリは共有されない. 仮想マシンはアイドルが続くと削除され, 最長寿命もある. — [Colab 公式 FAQ](https://research.google.com/colaboratory/faq.html)
- Colab の AI 機能は既定では Drive のファイルや秘密情報にアクセスしない. AI 機能に送ったプロンプトは最長 18 か月保持され, 人が確認する場合がある. — [Colab 公式 FAQ](https://research.google.com/colaboratory/faq.html)
- whisper.cpp は, Hugging Face 形式のファインチューニング済みモデルを `models/convert-h5-to-ggml.py` で GGML に変換する手順を示している. openai/whisper, whisper.cpp, 対象モデルの 3 つのリポジトリを取得し, `python3 ./whisper.cpp/models/convert-h5-to-ggml.py ./whisper-medium/ ./whisper .` の形で実行する. — [whisper.cpp models/README](https://github.com/ggml-org/whisper.cpp/blob/master/models/README.md)
- whisper.cpp は GGML モデルの整数量子化に対応し, `./build/bin/quantize` で q5_0 などに変換できる. — [whisper.cpp README](https://github.com/ggml-org/whisper.cpp)
- whisper.cpp の Core ML 版エンコーダは `./models/generate-coreml-model.sh` で生成する. Python 3.11 と `ane_transformers`, `openai-whisper`, `coremltools` が必要. — [whisper.cpp README](https://github.com/ggml-org/whisper.cpp)
- mlx-tune は, LoRA を統合したモデルの保存と, Hugging Face の Whisper モデルから MLX 形式への変換を備える. — [mlx-tune Audio Fine-Tuning](https://arahim.dev/mlx-tune/audio.html)
- LoRA のチェックポイントは約 60 MB, large-v2 の完全なチェックポイントは約 7 GB である. — [Vaibhavs10/fast-whisper-finetuning](https://github.com/Vaibhavs10/fast-whisper-finetuning)

### Inferences

- 推奨する流れ: 音声データと LoRA アダプタは Hugging Face Hub の非公開リポジトリか Google Drive の専用フォルダに置く. Colab ではアダプタだけを保存し(約 60 MB), Mac 側でベースモデルに統合して変換する. 7 GB の完全なモデルを何度も行き来させずに済む.
- LoRA の統合は PEFT の `merge_and_unload()` で行い, 統合後のモデルを `save_pretrained` で保存してから各変換器にかける. 検索の要約では, この手順で MLX(mlx-examples/whisper の `convert.py`)と CTranslate2(FP16)に変換したモデルカードが見つかったが, 該当ページは開いていない. CTranslate2 への変換コマンドは `ct2-transformers-converter` で, これは調査者の既存知識であり今回は確認していない.
- 8 bit で読み込んだまま学習した LoRA は, 統合の際には量子化していないベースモデルを読み直して適用するのが安全である. 量子化したモデルへの統合は精度が落ちる場合がある. これも調査者の既存知識による.
- プライバシーの面では, 声は個人を特定できる情報なので次の点に気をつける. Drive をマウントするノートブックでは出所の不明なコードを実行しない. データ用に別の Google アカウントか専用フォルダを使う. Hub のリポジトリは非公開にし, アクセストークンの権限を最小にする. Colab の AI 補助機能に音声の書き起こしを貼らない.
- Drive をマウントして大量の小さな音声ファイルを直接読むと遅いことが多い. まとめたアーカイブ(tar や Arrow 形式)を仮想マシンのローカルディスクに展開してから学習するほうが速い. 一般的な経験則であり, 出典は確認していない.
- 変換後は, 元の Hugging Face モデルと変換後のモデルで同じ音声の出力が一致するかを確かめる手順を入れるべきである. 変換時にトークナイザーや言語設定がずれる失敗がありうるためである.

### Gaps

- `convert-h5-to-ggml.py` が large-v3 と large-v3-turbo(メルが 128 次元)のファインチューニング済みモデルに問題なく対応するか, 確認できていない. 公式の例は medium である.
- ファインチューニング済みモデルの Core ML エンコーダを作る手順(Hugging Face 形式からの変換)は公式文書で確認できなかった.
- Hugging Face Hub の非公開リポジトリの容量上限と料金(2026 年時点)は調べていない.
- Google が Drive 上の利用者データを学習に使うかどうかの規約上の扱いは, 今回は一次情報で確認していない.

## 7. Colab 以外の選択肢

### Takeaway

無料で使える代替は Kaggle(T4 が 2 枚, 週 30 時間程度)と Lightning AI(無料枠あり)だが, どちらも 2026 年後半に条件が変わったという報告があり, 確認できたのは第三者の情報だけである. 使う前に各サービスの公式画面で確認する必要がある.

### Cited Findings

- Google Cloud は NVIDIA P100 のサポートを 2026 年 9 月 15 日に終了すると告知している(検索結果に表示された公式文書の題名と要約による. ページ本文は開いていない). — [Google Cloud: NVIDIA P100 end of support](https://docs.cloud.google.com/compute/docs/eol/p100-eos)
- Lightning AI の請求に関する公式 FAQ は, 条件を満たす無料プランの利用者に無償のクレジットが付与され, 計算, 推論, 保存に使えると述べている(検索の要約による. ページ本文は開いていない). — [Lightning AI billing FAQ](https://lightning.ai/docs/platform/overview/faq/billing.md)

### Inferences

以下は第三者サイトの検索要約に基づく情報で, どれも一次情報では確認できていない.

- Kaggle は 2026 年 9 月 15 日に P100 の提供をやめ, 電話番号を確認したアカウントに T4 を 2 枚(16 GB × 2)割り当てているという. 週あたりの GPU 枠は 30 時間程度, 1 セッションは最長 12 時間, 保存できる作業領域は 20 GB という記述が複数ある. Kaggle の公式文書は枠の時間数を明記しておらず, アカウント画面に表示される値が正である. — 参考: [aiagentskit.com の比較記事](https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/)
- Lightning AI の無料枠は, 月 15 クレジット(T4 で約 22 時間)という記述, 2026 年 9 月の料金改定で一度限りの付与に変わったという記述, 2026 年 11 月に無料の GPU 時間が最大 80 時間から 50 時間に, 保存容量が 200 GB から 50 GB に減ったという記述があり, 互いに食い違っている. T4 と L4 の時間単価も改定前後で数字が分かれている. — 参考: [usagepricing.com の変更記録](https://www.usagepricing.com/blueprint/activity/lightning-ai-2026-11-16-free-plan-gpu-hours-storage-cut)
- Kaggle は T4 が 2 枚あるが, Whisper の学習を 2 枚に分散させるには設定が要る. 1 枚だけ使うなら Colab の無料 T4 と同等で, 週 30 時間という枠がはっきりしている点が利点である. データは Kaggle Datasets に非公開で置く形になり, 個人の声を置く場所がもう 1 つ増える.
- この研究の規模では, Colab の従量課金(100 ユニット約 10 ドル)で足りる可能性が高い. 代替サービスは, Colab で GPU が割り当てられないときの予備として 1 つ用意しておけば十分と考える.
- 時間単価の安い GPU 貸しサービス(RunPod, Vast.ai, Modal など)も選択肢になりうるが, 今回は調べていない.

### Gaps

- Kaggle の現在の GPU 構成と週あたりの枠を, Kaggle 自身の文書や告知で確認できなかった.
- Lightning AI の 2026 年 12 月時点の無料枠と単価を公式の料金ページで確認できなかった.
- Paperspace Gradient, SageMaker Studio Lab などほかの無料枠の現状は調べていない.
- RunPod, Vast.ai, Modal などの時間単価は調べていない.

from typing import Optional

import torch
import torchaudio
from torch import nn

from sonalith.whisper import ops

# 全ての大きさで同じ値
SAMPLE_RATE = 16000
N_SAMPLES = 480000
N_FFT = 400
HOP_LENGTH = 160
N_FRAMES = 3000
AUDIO_POSITIONS = 1500
TEXT_POSITIONS = 448


class Attention(nn.Module):
    def __init__(self, d_model: int, heads: int):
        # 親クラスのコンストラクタを呼び出す
        super(Attention, self).__init__()

        # query に掛ける値 (ヘッドごとの次元の平方根の逆数) を保存
        self.scale = (d_model // heads) ** -0.5

        # query, key, value の射影の定義 (key はバイアスなし)
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model)

        # ヘッドへの分割と, 元に戻す演算の定義
        self.split = ops.SplitHeads(heads)
        self.merge = ops.MergeHeads()

        # スコアを確率に変える関数と, 出力の射影の定義
        self.softmax = nn.Softmax(dim=-1)
        self.out = nn.Linear(d_model, d_model)

    def forward(
        self, query: torch.Tensor, memory: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        query の各位置から memory を見て, 重み付きの和を取る関数

        Parameters
        ----------
        query: torch.Tensor
            (バッチ, 見る側の長さ, 次元) のテンソル
        memory: torch.Tensor
            (バッチ, 見られる側の長さ, 次元) のテンソル
        mask: Optional[torch.Tensor] = None
            スコアに足すマスク, None の場合は全ての位置を見る

        Returns
        ----------
        result: tuple[torch.Tensor, torch.Tensor]
            (バッチ, 見る側の長さ, 次元) の出力と, (バッチ, ヘッドの数,
            見る側の長さ, 見られる側の長さ) の注意の重み
        """
        # 射影してヘッドごとに分割
        q = self.split(self.q(query) * self.scale)
        k = self.split(self.k(memory))
        v = self.split(self.v(memory))

        # スコアの計算と, 確率への変換
        scores = torch.matmul(q, k.transpose(2, 3))
        if mask is not None:
            scores = scores + mask
        weights = self.softmax(scores)

        # 重み付きの和をヘッドごとに取り, 元の次元に戻して射影
        mixed = torch.matmul(weights, v)
        output = self.out(self.merge(mixed))
        result = (output, weights)

        return result


class FeedForward(nn.Module):
    def __init__(self, d_model: int):
        # 親クラスのコンストラクタを呼び出す
        super(FeedForward, self).__init__()

        # 4 倍に広げて戻す全結合 2 層と, 活性化関数の定義
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * d_model, d_model)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        位置ごとに全結合 2 層を通す関数

        Parameters
        ----------
        input: torch.Tensor
            (バッチ, 長さ, 次元) のテンソル

        Returns
        ----------
        output: torch.Tensor
            入力と同じ形のテンソル
        """
        output = self.fc2(self.act(self.fc1(input)))

        return output


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, heads: int):
        # 親クラスのコンストラクタを呼び出す
        super(EncoderLayer, self).__init__()

        # 自己注意と, その前の正規化の定義
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = Attention(d_model, heads)

        # 全結合と, その前の正規化の定義
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        自己注意と全結合を, それぞれ残差で包んで通す関数

        Parameters
        ----------
        x: torch.Tensor
            (バッチ, 長さ, 次元) のテンソル

        Returns
        ----------
        y: torch.Tensor
            入力と同じ形のテンソル
        """
        # 自己注意
        normed = self.norm1(x)
        attended, _ = self.attn(normed, normed)
        hidden = x + attended

        # 全結合
        y = hidden + self.mlp(self.norm2(hidden))

        return y


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, heads: int):
        # 親クラスのコンストラクタを呼び出す
        super(DecoderLayer, self).__init__()

        # 自己注意と, その前の正規化の定義
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = Attention(d_model, heads)

        # Encoder の出力への注意と, その前の正規化の定義
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = Attention(d_model, heads)

        # 全結合と, その前の正規化の定義
        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model)

    def forward(
        self, x: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """
        自己注意, Encoder の出力への注意, 全結合を, それぞれ残差で包んで
        通す関数

        Parameters
        ----------
        x: torch.Tensor
            (バッチ, トークンの数, 次元) のテンソル
        memory: torch.Tensor
            (バッチ, 音声の長さ, 次元) の Encoder の出力
        mask: torch.Tensor
            自己注意で後ろの位置を見ないためのマスク

        Returns
        ----------
        y: torch.Tensor
            x と同じ形のテンソル
        """
        # 自己注意
        normed = self.norm1(x)
        attended, _ = self.self_attn(normed, normed, mask)
        hidden = x + attended

        # Encoder の出力への注意
        attended, _ = self.cross_attn(self.norm2(hidden), memory)
        hidden = hidden + attended

        # 全結合
        y = hidden + self.mlp(self.norm3(hidden))

        return y


class Frontend(nn.Module):
    def __init__(self, n_mels: int):
        # 親クラスのコンストラクタを呼び出す
        super(Frontend, self).__init__()

        # パワーのメルスペクトログラムへの変換の定義
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
            n_mels=n_mels, norm="slaney", mel_scale="slaney"
        )

        # 対数の値への変換の定義
        self.log = ops.LogMel()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        16 kHz の波形を対数メルスペクトログラムに変える関数

        Parameters
        ----------
        waveform: torch.Tensor
            (バッチ, サンプル数) の波形

        Returns
        ----------
        log_mel: torch.Tensor
            (バッチ, メルの数, サンプル数 / 160) の対数メルスペクトログラム
        """
        log_mel = self.log(self.mel(waveform))

        return log_mel


class Encoder(nn.Module):
    def __init__(self, n_mels: int, d_model: int, heads: int, layers: int):
        # 親クラスのコンストラクタを呼び出す
        super(Encoder, self).__init__()

        # 長さを半分にする畳み込み 2 層と, 活性化関数の定義
        self.conv1 = nn.Conv1d(n_mels, d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(
            d_model, d_model, kernel_size=3, stride=2, padding=1
        )
        self.act = nn.GELU()

        # 位置の番号と, 位置の埋め込みの定義
        self.positions = ops.Positions()
        self.pos = nn.Embedding(AUDIO_POSITIONS, d_model)

        # 層の積み重ねと, 最後の正規化の定義
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, heads) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def embed(self, mel: torch.Tensor) -> torch.Tensor:
        """
        対数メルスペクトログラムを, 層に入れる前の表現に変える関数

        Parameters
        ----------
        mel: torch.Tensor
            (バッチ, メルの数, 3000) の対数メルスペクトログラム

        Returns
        ----------
        embedded: torch.Tensor
            (バッチ, 1500, 次元) のテンソル
        """
        # 畳み込みで特徴を取り出し, (バッチ, 長さ, 次元) に並べ替え
        features = self.act(self.conv2(self.act(self.conv1(mel))))
        frames = features.transpose(1, 2)

        # 位置の埋め込みを足す
        embedded = frames + self.pos(self.positions(frames))

        return embedded

    def forward_layers(self, mel: torch.Tensor) -> list[torch.Tensor]:
        """
        層に入れる前の表現と, 各層の出力を全て返す関数

        Parameters
        ----------
        mel: torch.Tensor
            (バッチ, メルの数, 3000) の対数メルスペクトログラム

        Returns
        ----------
        hidden_states: list[torch.Tensor]
            層に入れる前の表現と各層の出力 (長さは層の数 + 1), それぞれ
            (バッチ, 1500, 次元)
        """
        hidden = self.embed(mel)
        hidden_states = [hidden]
        for layer in self.layers:
            hidden = layer(hidden)
            hidden_states.append(hidden)

        return hidden_states

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        対数メルスペクトログラムから音声の表現を作る関数

        Parameters
        ----------
        mel: torch.Tensor
            (バッチ, メルの数, 3000) の対数メルスペクトログラム

        Returns
        ----------
        memory: torch.Tensor
            (バッチ, 1500, 次元) の音声の表現
        """
        memory = self.norm(self.forward_layers(mel)[-1])

        return memory


class Decoder(nn.Module):
    def __init__(self, d_model: int, heads: int, layers: int, vocab: int):
        # 親クラスのコンストラクタを呼び出す
        super(Decoder, self).__init__()

        # トークンの埋め込み, 位置の番号, 位置の埋め込みの定義
        self.tok = nn.Embedding(vocab, d_model)
        self.positions = ops.Positions()
        self.pos = nn.Embedding(TEXT_POSITIONS, d_model)

        # 後ろの位置を見ないためのマスクの定義
        self.mask = ops.CausalMask()

        # 層の積み重ねと, 最後の正規化の定義
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, heads) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(d_model)

        # 語彙への射影の定義 (重みはトークンの埋め込みと共有)
        self.proj = nn.Linear(d_model, vocab, bias=False)
        self.proj.weight = self.tok.weight

    def forward(
        self, tokens: torch.Tensor, memory: torch.Tensor
    ) -> torch.Tensor:
        """
        ここまでのトークンと音声の表現から, 次のトークンのスコアを出す関数

        Parameters
        ----------
        tokens: torch.Tensor
            (バッチ, トークンの数) のトークンの番号
        memory: torch.Tensor
            (バッチ, 音声の長さ, 次元) の Encoder の出力

        Returns
        ----------
        logits: torch.Tensor
            (バッチ, トークンの数, 語彙の数) のスコア
        """
        # トークンと位置の埋め込みを足す
        hidden = self.tok(tokens) + self.pos(self.positions(tokens))

        # マスクを作り, 層を順に通す
        mask = self.mask(hidden)
        for layer in self.layers:
            hidden = layer(hidden, memory, mask)

        # 正規化して語彙に射影
        logits = self.proj(self.norm(hidden))

        return logits


class Whisper(nn.Module):
    def __init__(
        self, n_mels: int, d_model: int, heads: int, encoder_layers: int,
        decoder_layers: int, vocab: int
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Whisper, self).__init__()

        # 前処理, Encoder, Decoder の定義
        self.frontend = Frontend(n_mels)
        self.encoder = Encoder(n_mels, d_model, heads, encoder_layers)
        self.decoder = Decoder(d_model, heads, decoder_layers, vocab)

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        波形から音声の表現を作る関数

        Parameters
        ----------
        waveform: torch.Tensor
            (バッチ, 480000) の 16 kHz の波形

        Returns
        ----------
        memory: torch.Tensor
            (バッチ, 1500, 次元) の音声の表現
        """
        memory = self.encoder(self.frontend(waveform))

        return memory

    def forward(
        self, waveform: torch.Tensor, tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        波形とここまでのトークンから, 次のトークンのスコアを出す関数

        Parameters
        ----------
        waveform: torch.Tensor
            (バッチ, 480000) の 16 kHz の波形
        tokens: torch.Tensor
            (バッチ, トークンの数) のトークンの番号

        Returns
        ----------
        logits: torch.Tensor
            (バッチ, トークンの数, 語彙の数) のスコア
        """
        logits = self.decoder(tokens, self.encode(waveform))

        return logits

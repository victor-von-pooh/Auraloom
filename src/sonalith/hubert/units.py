import torch
from torch import nn

from sonalith.whisper import ops

# 入力の波形のサンプリング周波数と, 出力の 1 つの位置が進むサンプル数
SAMPLE_RATE = 16000
HOP_LENGTH = 320

# 波形から特徴を取り出す畳み込みの, 核の幅と歩幅
CONV_KERNELS = [10, 3, 3, 3, 3, 2, 2]
CONV_STRIDES = [5, 2, 2, 2, 2, 2, 2]

# 位置を表す畳み込みの, 核の幅とグループの数
POSITION_KERNEL = 128
POSITION_GROUPS = 16


class Standardize(nn.Module):
    def __init__(self, eps: float = 1e-7):
        # 親クラスのコンストラクタを呼び出す
        super(Standardize, self).__init__()

        # 0 で割らないための小さな値を保存
        self.eps = eps

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        波形を, 発話ごとに平均 0, 分散 1 にそろえる関数

        Parameters
        ----------
        waveform: torch.Tensor
            (バッチ, サンプル数) の波形

        Returns
        ----------
        standardized: torch.Tensor
            入力と同じ形の波形
        """
        mean = waveform.mean(dim=-1, keepdim=True)
        variance = waveform.var(dim=-1, keepdim=True, correction=0)
        standardized = (waveform - mean) / torch.sqrt(variance + self.eps)

        return standardized


class FeatureExtractor(nn.Module):
    def __init__(self, channels: int):
        # 親クラスのコンストラクタを呼び出す
        super(FeatureExtractor, self).__init__()

        # 最初の畳み込みと, その後の正規化の定義
        self.conv0 = nn.Conv1d(
            1, channels, CONV_KERNELS[0], stride=CONV_STRIDES[0], bias=False
        )
        self.norm = nn.GroupNorm(channels, channels)

        # 残りの畳み込みの定義
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    channels, channels, kernel, stride=stride, bias=False
                )
                for kernel, stride in zip(
                    CONV_KERNELS[1:], CONV_STRIDES[1:], strict=True
                )
            ]
        )
        self.act = nn.GELU()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        波形から, 20 ミリ秒ごとの特徴を取り出す関数

        Parameters
        ----------
        waveform: torch.Tensor
            (バッチ, サンプル数) の波形

        Returns
        ----------
        features: torch.Tensor
            (バッチ, 長さ, チャンネルの数) のテンソル
        """
        # 最初の畳み込みと正規化
        hidden = self.act(self.norm(self.conv0(waveform.unsqueeze(1))))

        # 残りの畳み込みを順に通し, (バッチ, 長さ, チャンネル) に並べ替え
        for conv in self.convs:
            hidden = self.act(conv(hidden))
        features = hidden.transpose(1, 2)

        return features


class FeatureProjection(nn.Module):
    def __init__(self, channels: int, d_model: int):
        # 親クラスのコンストラクタを呼び出す
        super(FeatureProjection, self).__init__()

        # 正規化と, モデルの次元への射影の定義
        self.norm = nn.LayerNorm(channels)
        self.proj = nn.Linear(channels, d_model)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        畳み込みの特徴を, モデルの次元に変える関数

        Parameters
        ----------
        features: torch.Tensor
            (バッチ, 長さ, チャンネルの数) のテンソル

        Returns
        ----------
        projected: torch.Tensor
            (バッチ, 長さ, 次元) のテンソル
        """
        projected = self.proj(self.norm(features))

        return projected


class PositionalConv(nn.Module):
    def __init__(self, d_model: int):
        # 親クラスのコンストラクタを呼び出す
        super(PositionalConv, self).__init__()

        # 周りの位置から, 位置を表す値を作る畳み込みの定義
        self.conv = nn.Conv1d(
            d_model, d_model, POSITION_KERNEL, padding=POSITION_KERNEL // 2,
            groups=POSITION_GROUPS
        )
        self.act = nn.GELU()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        周りの位置の値から, 位置を表す値を作る関数

        Parameters
        ----------
        hidden: torch.Tensor
            (バッチ, 長さ, 次元) のテンソル

        Returns
        ----------
        position: torch.Tensor
            入力と同じ形のテンソル
        """
        # 核の幅が偶数で長さが 1 つ増えるので, 最後の 1 つを落とす
        convolved = self.conv(hidden.transpose(1, 2))[:, :, :-1]
        position = self.act(convolved).transpose(1, 2)

        return position


class Attention(nn.Module):
    def __init__(self, d_model: int, heads: int):
        # 親クラスのコンストラクタを呼び出す
        super(Attention, self).__init__()

        # query に掛ける値 (ヘッドごとの次元の平方根の逆数) を保存
        self.scale = (d_model // heads) ** -0.5

        # query, key, value の射影の定義
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)

        # ヘッドへの分割と, 元に戻す演算の定義
        self.split = ops.SplitHeads(heads)
        self.merge = ops.MergeHeads()

        # スコアを確率に変える関数と, 出力の射影の定義
        self.softmax = nn.Softmax(dim=-1)
        self.out = nn.Linear(d_model, d_model)

    def forward(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        各位置から全ての位置を見て, 重み付きの和を取る関数

        Parameters
        ----------
        hidden: torch.Tensor
            (バッチ, 長さ, 次元) のテンソル

        Returns
        ----------
        result: tuple[torch.Tensor, torch.Tensor]
            (バッチ, 長さ, 次元) の出力と, (バッチ, ヘッドの数, 長さ,
            長さ) の注意の重み
        """
        # 射影してヘッドごとに分割
        q = self.split(self.q(hidden) * self.scale)
        k = self.split(self.k(hidden))
        v = self.split(self.v(hidden))

        # スコアの計算と, 確率への変換
        weights = self.softmax(torch.matmul(q, k.transpose(2, 3)))

        # 重み付きの和をヘッドごとに取り, 元の次元に戻して射影
        mixed = torch.matmul(weights, v)
        output = self.out(self.merge(mixed))
        result = (output, weights)

        return result


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_hidden: int):
        # 親クラスのコンストラクタを呼び出す
        super(FeedForward, self).__init__()

        # 2 つの全結合と, その間の活性化関数の定義
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_hidden, d_model)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        次元を広げてから元に戻す全結合を通す関数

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
    def __init__(self, d_model: int, heads: int, d_hidden: int):
        # 親クラスのコンストラクタを呼び出す
        super(EncoderLayer, self).__init__()

        # 自己注意と, その後の正規化の定義
        self.attn = Attention(d_model, heads)
        self.norm1 = nn.LayerNorm(d_model)

        # 全結合と, その後の正規化の定義
        self.mlp = FeedForward(d_model, d_hidden)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        自己注意と全結合を, それぞれ残差で包み, 後ろで正規化して通す関数

        Whisper の層は正規化を前に置くが, この層は後ろに置く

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
        attended, _ = self.attn(x)
        hidden = self.norm1(x + attended)

        # 全結合
        y = self.norm2(hidden + self.mlp(hidden))

        return y


class Encoder(nn.Module):
    def __init__(self, d_model: int, heads: int, d_hidden: int, layers: int):
        # 親クラスのコンストラクタを呼び出す
        super(Encoder, self).__init__()

        # 位置を表す畳み込みと, その後の正規化の定義
        self.pos = PositionalConv(d_model)
        self.norm = nn.LayerNorm(d_model)

        # 層の積み重ねの定義
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, heads, d_hidden) for _ in range(layers)]
        )

    def embed(self, projected: torch.Tensor) -> torch.Tensor:
        """
        射影した特徴に位置を表す値を足し, 層に入れる前の表現にする関数

        Parameters
        ----------
        projected: torch.Tensor
            (バッチ, 長さ, 次元) のテンソル

        Returns
        ----------
        embedded: torch.Tensor
            入力と同じ形のテンソル
        """
        embedded = self.norm(projected + self.pos(projected))

        return embedded

    def forward_layers(self, projected: torch.Tensor) -> list[torch.Tensor]:
        """
        層に入れる前の表現と, 各層の出力を全て返す関数

        Parameters
        ----------
        projected: torch.Tensor
            (バッチ, 長さ, 次元) のテンソル

        Returns
        ----------
        hidden_states: list[torch.Tensor]
            層に入れる前の表現と各層の出力 (長さは層の数 + 1), それぞれ
            (バッチ, 長さ, 次元)
        """
        hidden = self.embed(projected)
        hidden_states = [hidden]
        for layer in self.layers:
            hidden = layer(hidden)
            hidden_states.append(hidden)

        return hidden_states

    def forward(self, projected: torch.Tensor) -> torch.Tensor:
        """
        射影した特徴から, 最後の層の表現を作る関数

        Parameters
        ----------
        projected: torch.Tensor
            (バッチ, 長さ, 次元) のテンソル

        Returns
        ----------
        output: torch.Tensor
            (バッチ, 長さ, 次元) の最後の層の出力
        """
        output = self.forward_layers(projected)[-1]

        return output


class Hubert(nn.Module):
    def __init__(
        self, channels: int, d_model: int, heads: int, d_hidden: int,
        layers: int
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Hubert, self).__init__()

        # 波形の正規化, 特徴の取り出し, 射影, Encoder の定義
        self.standardize = Standardize()
        self.extractor = FeatureExtractor(channels)
        self.projection = FeatureProjection(channels, d_model)
        self.encoder = Encoder(d_model, heads, d_hidden, layers)

    def project(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        波形から, Encoder に入れる特徴を作る関数

        Parameters
        ----------
        waveform: torch.Tensor
            (バッチ, サンプル数) の 16 kHz の波形

        Returns
        ----------
        projected: torch.Tensor
            (バッチ, 長さ, 次元) のテンソル, 1 つの位置は 20 ミリ秒
        """
        features = self.extractor(self.standardize(waveform))
        projected = self.projection(features)

        return projected

    def forward_layers(self, waveform: torch.Tensor) -> list[torch.Tensor]:
        """
        波形から, 層に入れる前の表現と各層の出力を全て作る関数

        Parameters
        ----------
        waveform: torch.Tensor
            (バッチ, サンプル数) の 16 kHz の波形

        Returns
        ----------
        hidden_states: list[torch.Tensor]
            層に入れる前の表現と各層の出力 (長さは層の数 + 1)
        """
        hidden_states = self.encoder.forward_layers(self.project(waveform))

        return hidden_states

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        波形から, 最後の層の表現を作る関数

        Parameters
        ----------
        waveform: torch.Tensor
            (バッチ, サンプル数) の 16 kHz の波形

        Returns
        ----------
        output: torch.Tensor
            (バッチ, 長さ, 次元) の最後の層の出力
        """
        output = self.encoder(self.project(waveform))

        return output

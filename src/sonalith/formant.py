"""口の形で決まる共鳴の周波数を, 学習せずに波形から直接測るモジュール"""

import math

import torch
from torch import nn

# 入力の波形のサンプリング周波数
SAMPLE_RATE = 16000

# 1 つの位置で見るサンプル数と, 位置が進むサンプル数 (40 ミリ秒と
# 20 ミリ秒. sonalith.pitch と同じ)
FRAME_LENGTH = 640
HOP_LENGTH = 320

# 声の通り道を表す式の次数と, 取り出す共鳴の数
ORDER = 16
N_FORMANTS = 3

# 共鳴と見なす周波数の範囲 (Hz) と, 山の幅の上限 (Hz)
FREQUENCY_MIN = 90.0
FREQUENCY_MAX = 5500.0
BANDWIDTH_MAX = 400.0

# 高い周波数を持ち上げる強さ
PREEMPHASIS = 0.97


class Formant(nn.Module):
    def __init__(self, floor: float = 1e-8):
        # 親クラスのコンストラクタを呼び出す
        super(Formant, self).__init__()

        # 音が無い位置でも式を解けるように足す小さな値を保存
        self.floor = floor

        # 区間の両端を小さくする窓の定義
        self.register_buffer(
            "window", torch.hamming_window(FRAME_LENGTH), persistent=False
        )

        # 相関の行列を組み立てるための, ずれの表の定義
        index = torch.arange(ORDER)
        self.register_buffer(
            "lags", (index.unsqueeze(0) - index.unsqueeze(1)).abs(),
            persistent=False
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        波形から, 20 ミリ秒ごとの共鳴の周波数 (フォルマント) を測る関数

        短い区間を「直前の数サンプルの重み付きの和」で表す式を求め
        (線形予測), その式が強める周波数を共鳴とする

        Parameters
        ----------
        waveform: torch.Tensor
            (バッチ, サンプル数) の 16 kHz の波形

        Returns
        ----------
        formants: torch.Tensor
            (バッチ, 長さ, 3) のテンソル. 低いほうから 3 つの共鳴の
            周波数 (Hz), 見つからない場合は 0
        """
        # 高い周波数を持ち上げてから, 短い区間に切り分けて窓を掛ける
        emphasized = waveform[..., 1:] - PREEMPHASIS * waveform[..., :-1]
        emphasized = torch.cat([waveform[..., :1], emphasized], dim=-1)
        frames = emphasized.unfold(-1, FRAME_LENGTH, HOP_LENGTH)
        frames = frames * self.window

        # 自己相関を, 周波数に分解して計算
        spectrum = torch.fft.rfft(frames, n=2 * FRAME_LENGTH)
        correlation = torch.fft.irfft(spectrum.abs() ** 2)[..., :ORDER + 1]

        # 直前のサンプルに掛ける重みを, 相関の式を解いて求める
        matrix = correlation[..., self.lags]
        ridge = self.floor + 1e-6 * correlation[..., :1]
        matrix = matrix + ridge.unsqueeze(-1) * torch.eye(
            ORDER, device=waveform.device
        )
        weights = torch.linalg.solve(matrix, correlation[..., 1:])

        # 式が強める周波数は, 式の根の向きから求まる
        companion = torch.zeros_like(matrix)
        companion[..., 0, :] = weights
        companion[..., 1:, :-1] = torch.eye(ORDER - 1, device=waveform.device)
        roots = torch.linalg.eigvals(companion)
        frequency = roots.angle() * SAMPLE_RATE / (2 * math.pi)
        bandwidth = -roots.abs().clamp(min=1e-8).log() * SAMPLE_RATE / math.pi

        # 範囲の中にあり, 山が鋭いものだけを, 低いほうから取り出す
        valid = (
            (frequency > FREQUENCY_MIN) & (frequency < FREQUENCY_MAX)
            & (bandwidth < BANDWIDTH_MAX)
        )
        frequency = torch.where(
            valid, frequency, torch.full_like(frequency, math.inf)
        )
        lowest, _ = frequency.sort(dim=-1)
        lowest = lowest[..., :N_FORMANTS]
        formants = torch.where(
            lowest.isinf(), torch.zeros_like(lowest), lowest
        )

        return formants

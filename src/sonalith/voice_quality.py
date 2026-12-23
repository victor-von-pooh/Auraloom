"""声の質 (こもり, 息漏れ) を, 学習せずに波形から直接測るモジュール"""

import torch
from torch import nn

# 入力の波形のサンプリング周波数
SAMPLE_RATE = 16000

# 1 つの位置で見るサンプル数と, 位置が進むサンプル数 (40 ミリ秒と
# 20 ミリ秒. sonalith.pitch と同じ)
FRAME_LENGTH = 640
HOP_LENGTH = 320

# 周波数に分解するときの長さ
N_FFT = 1024

# 傾きを測るための, 低い帯域と高い帯域の境目 (Hz)
LOW_BAND = 1000.0
HIGH_BAND = 4000.0

# 周期を探す高さの範囲 (Hz)
F0_MIN = 60.0
F0_MAX = 400.0


class VoiceQuality(nn.Module):
    def __init__(self, floor: float = 1e-10):
        # 親クラスのコンストラクタを呼び出す
        super(VoiceQuality, self).__init__()

        # 対数を取る値の下限を保存
        self.floor = floor

        # 区間の両端を小さくする窓の定義
        self.register_buffer(
            "window", torch.hann_window(FRAME_LENGTH), persistent=False
        )

        # 帯域の境目と, 周期を探す範囲を, 番号に直して保存
        self.low_bin = int(LOW_BAND * N_FFT / SAMPLE_RATE)
        self.high_bin = int(HIGH_BAND * N_FFT / SAMPLE_RATE)
        self.lag_min = int(SAMPLE_RATE / F0_MAX)
        self.lag_max = int(SAMPLE_RATE / F0_MIN)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        波形から, 20 ミリ秒ごとの声の質を測る関数

        Parameters
        ----------
        waveform: torch.Tensor
            (バッチ, サンプル数) の 16 kHz の波形

        Returns
        ----------
        features: torch.Tensor
            (バッチ, 長さ, 2) のテンソル. 順に, スペクトルの傾き
            (1 kHz より下の強さと, 1 kHz から 4 kHz の強さの比, dB.
            大きいほど高い成分が弱い), 周期の際立ち (ケプストラムの山が
            周りよりどれだけ高いか. 小さいほど息漏れや雑音が多い)
        """
        # 短い区間に切り分け, 周波数ごとの強さを求める
        frames = waveform.unfold(-1, FRAME_LENGTH, HOP_LENGTH) * self.window
        power = torch.fft.rfft(frames, n=N_FFT).abs() ** 2

        # 低い帯域と高い帯域の強さの比
        low = power[..., :self.low_bin].sum(dim=-1).clamp(min=self.floor)
        high = power[..., self.low_bin:self.high_bin].sum(dim=-1)
        tilt = 10 * torch.log10(low / high.clamp(min=self.floor))

        # 強さの対数をもう一度分解すると, 倍音の間隔が 1 つの山になる
        # (ケプストラム). 声の周期に当たる範囲で, 山の高さを測る
        decibel = 10 * torch.log10(power.clamp(min=self.floor))
        cepstrum = torch.fft.irfft(decibel)
        window = cepstrum[..., self.lag_min:self.lag_max + 1]
        peak, _ = window.max(dim=-1)
        prominence = peak - window.mean(dim=-1)
        features = torch.stack([tilt, prominence], dim=-1)

        return features

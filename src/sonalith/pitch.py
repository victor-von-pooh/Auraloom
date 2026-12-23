"""声の高さと大きさを, 学習せずに波形から直接測るモジュール"""

import torch
from torch import nn

# 入力の波形のサンプリング周波数
SAMPLE_RATE = 16000

# 1 つの位置で見るサンプル数と, 位置が進むサンプル数 (40 ミリ秒と
# 20 ミリ秒. 進む幅は Whisper と HuBERT の Encoder の出力と同じ)
FRAME_LENGTH = 640
HOP_LENGTH = 320

# 探す高さの範囲 (Hz)
F0_MIN = 60.0
F0_MAX = 400.0


class Pitch(nn.Module):
    def __init__(
        self, threshold: float = 0.5, ratio: float = 0.9,
        floor: float = 1e-10
    ):
        # 親クラスのコンストラクタを呼び出す
        super(Pitch, self).__init__()

        # 声があると見なす自己相関の下限, 山を候補に残す高さの割合,
        # 対数を取る値の下限を保存
        self.threshold = threshold
        self.ratio = ratio
        self.floor = floor

        # 探す周期の範囲 (サンプル数) を保存
        self.lag_min = int(SAMPLE_RATE / F0_MAX)
        self.lag_max = int(SAMPLE_RATE / F0_MIN)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        波形から, 20 ミリ秒ごとの声の高さと大きさを測る関数

        短い区間を自分自身とずらして重ね, 最もよく重なるずれを周期とする
        (自己相関)

        Parameters
        ----------
        waveform: torch.Tensor
            (バッチ, サンプル数) の 16 kHz の波形

        Returns
        ----------
        features: torch.Tensor
            (バッチ, 長さ, 3) のテンソル. 順に, 高さ (Hz の 2 を底とする
            対数, 声が無い位置は 0), 声があるか (1 か 0), 大きさ
            (二乗平均の常用対数)
        """
        # 短い区間に切り分け, 区間ごとに平均を引く
        frames = waveform.unfold(-1, FRAME_LENGTH, HOP_LENGTH)
        frames = frames - frames.mean(dim=-1, keepdim=True)

        # 自己相関を, 周波数に分解して計算
        spectrum = torch.fft.rfft(frames, n=2 * FRAME_LENGTH)
        correlation = torch.fft.irfft(spectrum.abs() ** 2)[..., :FRAME_LENGTH]

        # ずらすほど重なるサンプルが減るので, その数で割って補正
        overlap = FRAME_LENGTH - torch.arange(
            FRAME_LENGTH, device=waveform.device
        )
        correlation = correlation / overlap
        energy = correlation[..., :1].clamp(min=self.floor)
        normalized = correlation / energy

        # 探す範囲の中で, 両隣より大きい山を候補にする
        window = normalized[..., self.lag_min:self.lag_max + 1]
        center = window[..., 1:-1]
        is_peak = (center >= window[..., :-2]) & (center > window[..., 2:])

        # 周期の整数倍のずれでも同じようによく重なるので, 最も高い山に
        # 近い高さの山のうち, ずれが最も小さいものを選ぶ
        peak, _ = center.max(dim=-1, keepdim=True)
        candidate = is_peak & (center >= self.ratio * peak)
        index = candidate.to(torch.int64).argmax(dim=-1)
        peak = center.gather(-1, index.unsqueeze(-1))[..., 0]
        f0 = SAMPLE_RATE / (index + self.lag_min + 1)

        # 重なりが弱い位置は, 声が無いと見なす
        voiced = (peak > self.threshold).to(waveform.dtype)
        height = torch.log2(f0) * voiced
        loudness = torch.log10(energy[..., 0])
        features = torch.stack([height, voiced, loudness], dim=-1)

        return features

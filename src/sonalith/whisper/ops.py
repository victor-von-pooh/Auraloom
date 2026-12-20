import torch
from torch import nn


class CausalMask(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(CausalMask, self).__init__()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        自分より後ろの位置を見ないための注意のマスクを作る関数

        Parameters
        ----------
        input: torch.Tensor
            (バッチ, 長さ, ...) の小数のテンソル (値は使わず, 長さ, 型,
            保存場所だけを使う)

        Returns
        ----------
        mask: torch.Tensor
            (長さ, 長さ) のテンソル, 後ろの位置は負の無限大, 他は 0
        """
        # 対角より上だけを負の無限大にした行列
        length = input.shape[1]
        full = torch.full(
            (length, length), float("-inf"), dtype=input.dtype,
            device=input.device
        )
        mask = torch.triu(full, diagonal=1)

        return mask


class LogMel(nn.Module):
    def __init__(self, floor: float = 1e-10, dynamic_range: float = 8.0):
        # 親クラスのコンストラクタを呼び出す
        super(LogMel, self).__init__()

        # 対数を取る前の下限を保存
        self.floor = floor

        # 最大値から残す幅を保存
        self.dynamic_range = dynamic_range

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        メルスペクトログラムを Whisper の入力の対数の値に変える関数

        Parameters
        ----------
        input: torch.Tensor
            (バッチ, メルの数, フレーム数 + 1) のパワーのメルスペクトログラム

        Returns
        ----------
        log_mel: torch.Tensor
            (バッチ, メルの数, フレーム数) の対数メルスペクトログラム
        """
        # 最後のフレームを除いて常用対数に変換
        power = input[..., :-1]
        log_spec = torch.log10(torch.clamp(power, min=self.floor))

        # 音声ごとの最大値から決めた幅より小さい値の切り上げ
        peak = log_spec.amax(dim=(-2, -1), keepdim=True)
        log_spec = torch.maximum(log_spec, peak - self.dynamic_range)

        # 値の範囲の調整
        log_mel = (log_spec + 4.0) / 4.0

        return log_mel


class Positions(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(Positions, self).__init__()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        (バッチ, 長さ, ...) の入力から, 位置の番号 (0, 1, ...) を作る関数

        位置の埋め込み (nn.Embedding) の入力に使う

        Parameters
        ----------
        input: torch.Tensor
            2 次元以上のテンソル (値は使わず, 長さと保存場所だけを使う)

        Returns
        ----------
        positions: torch.Tensor
            (長さ,) の int64
        """
        positions = torch.arange(input.shape[1], device=input.device)

        return positions


class SplitHeads(nn.Module):
    def __init__(self, heads: int):
        # 親クラスのコンストラクタを呼び出す
        super(SplitHeads, self).__init__()

        # ヘッドの数を保存
        self.heads = heads

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        最後の次元をヘッドごとに分ける関数

        Parameters
        ----------
        input: torch.Tensor
            (バッチ, 長さ, 次元) のテンソル

        Returns
        ----------
        split: torch.Tensor
            (バッチ, ヘッドの数, 長さ, 次元 / ヘッドの数) のテンソル
        """
        batch, length, size = input.shape
        grouped = input.reshape(batch, length, self.heads, size // self.heads)
        split = grouped.transpose(1, 2)

        return split


class MergeHeads(nn.Module):
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(MergeHeads, self).__init__()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        ヘッドごとに分けた次元を 1 つに戻す関数

        Parameters
        ----------
        input: torch.Tensor
            (バッチ, ヘッドの数, 長さ, ヘッドごとの次元) のテンソル

        Returns
        ----------
        merged: torch.Tensor
            (バッチ, 長さ, ヘッドの数 × ヘッドごとの次元) のテンソル
        """
        batch, heads, length, size = input.shape
        merged = input.transpose(1, 2).reshape(batch, length, heads * size)

        return merged

import torch

from sonalith.whisper import ops


def test_causal_mask() -> None:
    """
    後ろの位置だけが負の無限大になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    mask = ops.CausalMask()(torch.zeros(2, 3, 4))
    expected = torch.tensor([
        [0.0, float("-inf"), float("-inf")],
        [0.0, 0.0, float("-inf")],
        [0.0, 0.0, 0.0]
    ])

    assert torch.equal(mask, expected)


def test_causal_mask_dtype() -> None:
    """
    マスクの型が入力の型と同じになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    mask = ops.CausalMask()(torch.zeros(1, 2, 4, dtype=torch.float16))

    assert mask.dtype == torch.float16


def test_log_mel() -> None:
    """
    最後のフレームを除き, 値を決めた範囲に収めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 最大値 1 (対数で 0) と, 幅より小さい値を持つ入力
    power = torch.tensor([[[1.0, 1e-12, 5.0], [1e-2, 1e-4, 5.0]]])
    log_mel = ops.LogMel()(power)
    expected = torch.tensor([[[1.0, -1.0], [0.5, 0.0]]])

    assert log_mel.shape == (1, 2, 2)
    assert torch.allclose(log_mel, expected)


def test_positions() -> None:
    """
    長さの分だけ 0 からの番号を作ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    positions = ops.Positions()(torch.zeros(2, 5, 3))

    assert torch.equal(positions, torch.arange(5))


def test_split_and_merge_heads() -> None:
    """
    ヘッドに分けた値を元に戻すと, 入力と同じになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8)
    split = ops.SplitHeads(4)(x)
    merged = ops.MergeHeads()(split)

    assert split.shape == (2, 4, 3, 2)
    assert torch.equal(split[0, 1, 0], x[0, 0, 2:4])
    assert torch.equal(merged, x)

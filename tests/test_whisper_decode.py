import torch
from transformers import WhisperForConditionalGeneration

from sonalith.whisper import decode, units


def test_pad_or_trim() -> None:
    """
    波形の長さを 30 秒にそろえることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    short = decode.pad_or_trim(torch.ones(1, 100))
    long = decode.pad_or_trim(torch.ones(1, units.N_SAMPLES + 5))

    assert short.shape == (1, units.N_SAMPLES)
    assert short[0, :100].sum() == 100
    assert short[0, 100:].sum() == 0
    assert long.shape == (1, units.N_SAMPLES)


def test_greedy_decode(
    small_model: units.Whisper, reference: WhisperForConditionalGeneration
) -> None:
    """
    1 つずつ選んだトークンが transformers の実装と同じことを確かめる関数

    Parameters
    ----------
    small_model: units.Whisper
        このパッケージのモデル
    reference: WhisperForConditionalGeneration
        比べる相手のモデル

    Returns
    ----------
    None
    """
    torch.manual_seed(7)
    waveform = torch.randn(1, units.N_SAMPLES) * 0.1
    prefix = [1, 5]
    generated = decode.greedy_decode(
        small_model, waveform, prefix, 2, max_tokens=6
    )

    # 同じメルスペクトログラムから, 比べる相手でも 1 つずつ選ぶ
    with torch.no_grad():
        mel = small_model.frontend(waveform)
        tokens = torch.tensor([prefix])
        expected = []
        for _ in range(6):
            logits = reference(
                input_features=mel, decoder_input_ids=tokens
            ).logits
            token = int(logits[0, -1].argmax())
            if token == 2:
                break
            expected.append(token)
            tokens = torch.cat([tokens, torch.tensor([[token]])], dim=1)

    assert generated == expected

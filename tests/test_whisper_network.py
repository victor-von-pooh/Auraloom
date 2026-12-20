import math

import pytest
import torch
import transformers

from sonalith.whisper import decode, pretrained

# 公開されている重みを取得するテスト. 既定では動かさず,
# pytest -m network で動かす
pytestmark = pytest.mark.network


def make_waveform() -> torch.Tensor:
    """
    比べるための 3 秒の合成の波形を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    waveform: torch.Tensor
        (1, 48000) の波形 (高さの変わる音と小さな雑音)
    """
    torch.manual_seed(0)
    time = torch.arange(48000) / 16000
    tone = torch.sin(2 * math.pi * (220 + 200 * time) * time)
    waveform = (0.3 * tone + 0.01 * torch.randn(48000)).unsqueeze(0)

    return waveform


@pytest.mark.parametrize("size", list(pretrained.SIZES))
def test_published_weights_match(size: str) -> None:
    """
    公開されている重みを読み, 前処理とスコアが transformers の実装と
    同じになることを確かめる関数

    Parameters
    ----------
    size: str
        大きさの名前

    Returns
    ----------
    None
    """
    hub = pretrained.SIZES[size]["hub"]
    model = pretrained.build_whisper(size)

    # 同じ波形から, メルスペクトログラムとスコアを両方で計算
    waveform = make_waveform()
    extractor = transformers.WhisperFeatureExtractor.from_pretrained(hub)
    features = extractor(
        waveform[0].numpy(), sampling_rate=16000, return_tensors="pt"
    ).input_features
    reference = transformers.WhisperForConditionalGeneration.from_pretrained(
        hub, dtype=torch.float32
    )
    reference.eval()
    tokens = torch.tensor([[reference.config.decoder_start_token_id]])
    fixed = decode.pad_or_trim(waveform)
    with torch.no_grad():
        expected = reference(input_features=features, decoder_input_ids=tokens)
        mel = model.frontend(fixed)
        logits = model(fixed, tokens)

    assert torch.allclose(mel, features, atol=1e-3)
    assert torch.allclose(logits, expected.logits, atol=1e-2)
    assert int(logits[0, -1].argmax()) == int(expected.logits[0, -1].argmax())

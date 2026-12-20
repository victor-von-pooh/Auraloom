import pytest
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

from sonalith.whisper import pretrained, units

# テスト用の小さな Whisper の形
SMALL = {
    "n_mels": 80, "d_model": 64, "heads": 4, "encoder_layers": 2,
    "decoder_layers": 2, "vocab": 120
}


@pytest.fixture(scope="session")
def reference() -> WhisperForConditionalGeneration:
    """
    乱数の重みを持つ小さな transformers の Whisper を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    model: WhisperForConditionalGeneration
        比べる相手のモデル (重みは取得しない)
    """
    torch.manual_seed(0)
    config = WhisperConfig(
        vocab_size=SMALL["vocab"], num_mel_bins=SMALL["n_mels"],
        d_model=SMALL["d_model"], encoder_layers=SMALL["encoder_layers"],
        decoder_layers=SMALL["decoder_layers"],
        encoder_attention_heads=SMALL["heads"],
        decoder_attention_heads=SMALL["heads"],
        encoder_ffn_dim=4 * SMALL["d_model"],
        decoder_ffn_dim=4 * SMALL["d_model"], max_source_positions=1500,
        max_target_positions=448, pad_token_id=0, bos_token_id=1,
        eos_token_id=2, decoder_start_token_id=1, suppress_tokens=None,
        begin_suppress_tokens=None
    )
    model = WhisperForConditionalGeneration(config)
    model.eval()

    return model


@pytest.fixture(scope="session")
def small_model(reference: WhisperForConditionalGeneration) -> units.Whisper:
    """
    比べる相手と同じ重みを読んだ, このパッケージのモデルを作る関数

    Parameters
    ----------
    reference: WhisperForConditionalGeneration
        比べる相手のモデル

    Returns
    ----------
    model: units.Whisper
        このパッケージのモデル
    """
    model = units.Whisper(**SMALL)
    pretrained.load_reference_weights(model, reference)
    model.eval()

    return model

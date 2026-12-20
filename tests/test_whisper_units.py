import torch
from transformers import WhisperForConditionalGeneration

from conftest import SMALL
from sonalith.whisper import ops, units

D_MODEL = SMALL["d_model"]
HEADS = SMALL["heads"]


def test_attention_alone() -> None:
    """
    注意を単独で動かし, 出力の形と重みの和を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    attention = units.Attention(D_MODEL, HEADS)
    query = torch.randn(2, 5, D_MODEL)
    memory = torch.randn(2, 9, D_MODEL)
    output, weights = attention(query, memory)
    total = weights.sum(dim=-1)

    assert output.shape == (2, 5, D_MODEL)
    assert weights.shape == (2, HEADS, 5, 9)
    assert torch.allclose(total, torch.ones_like(total), atol=1e-5)


def test_attention_mask_hides_later_positions() -> None:
    """
    マスクを渡すと, 後ろの位置を変えても前の出力が変わらないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    torch.manual_seed(1)
    attention = units.Attention(D_MODEL, HEADS)
    x = torch.randn(1, 6, D_MODEL)
    changed = x.clone()
    changed[0, 4:] = torch.randn(2, D_MODEL)
    mask = ops.CausalMask()(x)
    with torch.no_grad():
        before, _ = attention(x, x, mask)
        after, _ = attention(changed, changed, mask)

    assert torch.allclose(before[0, :4], after[0, :4], atol=1e-6)
    assert not torch.allclose(before[0, 4:], after[0, 4:], atol=1e-6)


def test_layers_alone() -> None:
    """
    Encoder の 1 層と Decoder の 1 層を単独で動かせることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    torch.manual_seed(2)
    x = torch.randn(1, 7, D_MODEL)
    memory = torch.randn(1, 11, D_MODEL)
    encoded = units.EncoderLayer(D_MODEL, HEADS)(memory)
    decoded = units.DecoderLayer(D_MODEL, HEADS)(
        x, memory, ops.CausalMask()(x)
    )

    assert encoded.shape == memory.shape
    assert decoded.shape == x.shape


def test_frontend_alone() -> None:
    """
    前処理を単独で動かし, 30 秒の波形が 3000 フレームになることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    frontend = units.Frontend(SMALL["n_mels"])
    log_mel = frontend(torch.zeros(1, units.N_SAMPLES))

    assert log_mel.shape == (1, SMALL["n_mels"], units.N_FRAMES)


def test_encoder_matches_reference(
    small_model: units.Whisper, reference: WhisperForConditionalGeneration
) -> None:
    """
    Encoder の各層の出力が transformers の実装と同じことを確かめる関数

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
    torch.manual_seed(3)
    mel = torch.randn(2, SMALL["n_mels"], units.N_FRAMES)
    with torch.no_grad():
        expected = reference.model.encoder(mel, output_hidden_states=True)
        hidden_states = small_model.encoder.forward_layers(mel)
        memory = small_model.encoder(mel)

    assert len(hidden_states) == SMALL["encoder_layers"] + 1
    for actual, wanted in zip(
        hidden_states[:-1], expected.hidden_states[:-1], strict=True
    ):
        assert torch.allclose(actual, wanted, atol=1e-5)
    assert torch.allclose(memory, expected.last_hidden_state, atol=1e-5)


def test_decoder_matches_reference(
    small_model: units.Whisper, reference: WhisperForConditionalGeneration
) -> None:
    """
    音声の表現を渡して Decoder だけを動かし, transformers の実装と
    同じことを確かめる関数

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
    torch.manual_seed(4)
    memory = torch.randn(1, units.AUDIO_POSITIONS, D_MODEL)
    tokens = torch.randint(0, SMALL["vocab"], (1, 5))
    with torch.no_grad():
        hidden = reference.model.decoder(
            input_ids=tokens, encoder_hidden_states=memory
        ).last_hidden_state
        expected = reference.proj_out(hidden)
        actual = small_model.decoder(tokens, memory)

    assert torch.allclose(actual, expected, atol=1e-5)


def test_layer_matches_reference(
    small_model: units.Whisper, reference: WhisperForConditionalGeneration
) -> None:
    """
    モデルから取り出した Encoder の 1 層が, transformers の同じ層と
    同じ計算をすることを確かめる関数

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
    torch.manual_seed(5)
    x = torch.randn(1, 20, D_MODEL)
    with torch.no_grad():
        expected = reference.model.encoder.layers[1](x, None)
        actual = small_model.encoder.layers[1](x)
    if isinstance(expected, tuple):
        expected = expected[0]

    assert torch.allclose(actual, expected, atol=1e-5)


def test_whisper_matches_reference(
    small_model: units.Whisper, reference: WhisperForConditionalGeneration
) -> None:
    """
    波形からのスコアが transformers の実装と同じことを確かめる関数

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
    torch.manual_seed(6)
    waveform = torch.randn(1, units.N_SAMPLES) * 0.1
    tokens = torch.randint(0, SMALL["vocab"], (1, 7))
    with torch.no_grad():
        mel = small_model.frontend(waveform)
        expected = reference(input_features=mel, decoder_input_ids=tokens)
        actual = small_model(waveform, tokens)

    assert torch.allclose(actual, expected.logits, atol=1e-5)

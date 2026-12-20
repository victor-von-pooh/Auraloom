import pytest
from transformers import WhisperForConditionalGeneration

from conftest import SMALL
from sonalith.whisper import pretrained, units


def test_every_weight_is_converted(
    reference: WhisperForConditionalGeneration
) -> None:
    """
    transformers の全ての重みが, このパッケージの重みに 1 対 1 で
    対応することを確かめる関数

    Parameters
    ----------
    reference: WhisperForConditionalGeneration
        比べる相手のモデル

    Returns
    ----------
    None
    """
    converted = pretrained.convert_state_dict(reference.state_dict())
    model = units.Whisper(**SMALL)
    expected = {
        key for key in model.state_dict() if not key.startswith("frontend.")
    }

    assert set(converted) == expected


def test_convert_key() -> None:
    """
    重みの名前の付け替えを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    cases = {
        "model.encoder.conv1.weight": "encoder.conv1.weight",
        "model.encoder.layers.3.self_attn.k_proj.weight":
            "encoder.layers.3.attn.k.weight",
        "model.encoder.layers.3.final_layer_norm.bias":
            "encoder.layers.3.norm2.bias",
        "model.decoder.layers.1.self_attn.out_proj.bias":
            "decoder.layers.1.self_attn.out.bias",
        "model.decoder.layers.1.encoder_attn.q_proj.weight":
            "decoder.layers.1.cross_attn.q.weight",
        "model.decoder.layers.1.final_layer_norm.weight":
            "decoder.layers.1.norm3.weight",
        "model.decoder.layers.1.fc2.bias": "decoder.layers.1.mlp.fc2.bias",
        "model.decoder.embed_tokens.weight": "decoder.tok.weight"
    }
    for key, expected in cases.items():
        assert pretrained.convert_key(key) == expected

    assert pretrained.convert_key("something.else") is None


def test_tiny_has_published_number_of_parameters() -> None:
    """
    tiny のパラメータ数が, 公開されているものと同じことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = pretrained.build_whisper("tiny", load_weights=False)
    count = sum(parameter.numel() for parameter in model.parameters())

    assert count == 37760640


def test_unknown_size() -> None:
    """
    無い大きさの名前を渡すとエラーになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError):
        pretrained.build_whisper("huge")

import re
from typing import Optional

import torch
from transformers import WhisperForConditionalGeneration

from sonalith.whisper import units

# 大きさごとの値 (Hugging Face で公開されている重みの名前と形)
SIZES = {
    "tiny": {
        "hub": "openai/whisper-tiny", "n_mels": 80, "d_model": 384,
        "heads": 6, "encoder_layers": 4, "decoder_layers": 4,
        "vocab": 51865
    },
    "large-v3-turbo": {
        "hub": "openai/whisper-large-v3-turbo", "n_mels": 128,
        "d_model": 1280, "heads": 20, "encoder_layers": 32,
        "decoder_layers": 4, "vocab": 51866
    }
}

# transformers の Whisper の重みの名前から, このパッケージの名前への
# 付け替え (上から見て最初に当たった 1 つを使う)
LAYER = r"model\.(encoder|decoder)\.layers\.(\d+)\."
REMAP = [
    (r"model\.(encoder|decoder)\.embed_positions\.", r"\1.pos."),
    (r"model\.(encoder|decoder)\.layer_norm\.", r"\1.norm."),
    (r"model\.encoder\.(conv1|conv2)\.", r"encoder.\1."),
    (r"model\.decoder\.embed_tokens\.", "decoder.tok."),
    (LAYER + r"self_attn\.(q|k|v|out)_proj\.", r"\1.layers.\2.ATTN.\3."),
    (LAYER + r"encoder_attn\.(q|k|v|out)_proj\.",
     r"\1.layers.\2.cross_attn.\3."),
    (LAYER + r"self_attn_layer_norm\.", r"\1.layers.\2.norm1."),
    (LAYER + r"encoder_attn_layer_norm\.", r"\1.layers.\2.norm2."),
    (LAYER + r"final_layer_norm\.", r"\1.layers.\2.NORM."),
    (LAYER + r"(fc1|fc2)\.", r"\1.layers.\2.mlp.\3.")
]

# Encoder と Decoder で名前が違う部品 (自己注意と, 全結合の前の正規化)
LAYER_NAMES = {
    "encoder": {"ATTN": "attn", "NORM": "norm2"},
    "decoder": {"ATTN": "self_attn", "NORM": "norm3"}
}


def convert_key(key: str) -> Optional[str]:
    """
    transformers の重みの名前を, このパッケージの名前に付け替える関数

    Parameters
    ----------
    key: str
        transformers の Whisper の state_dict のキー

    Returns
    ----------
    converted: Optional[str]
        付け替えた後のキー, 当てはまる付け替えが無い場合は None
    """
    for pattern, replacement in REMAP:
        match = re.match(pattern, key)
        if match is None:
            continue

        # Encoder と Decoder で違う部品の名前の置き換え
        converted = match.expand(replacement) + key[match.end():]
        for mark, name in LAYER_NAMES[converted.split(".")[0]].items():
            converted = converted.replace(mark, name)
        return converted

    return None


def convert_state_dict(state: dict) -> dict:
    """
    transformers の Whisper の重みを, このパッケージの形に変える関数

    Parameters
    ----------
    state: dict
        transformers の Whisper の state_dict

    Returns
    ----------
    converted: dict
        Encoder と Decoder の state_dict (前処理の値は含まない)

    Raises
    ----------
    ValueError
        付け替えが当てはまらない重みがある場合
    """
    # 出力の重みはトークンの埋め込みと共有しているので読まない
    converted = {}
    unknown = []
    for key, value in state.items():
        if key == "proj_out.weight":
            continue
        name = convert_key(key)
        if name is None:
            unknown.append(key)
            continue
        converted[name] = value.to(torch.float32)
    if unknown:
        raise ValueError(f"読み方の分からない重みがあります: {unknown}")

    # 共有している出力の重み
    converted["decoder.proj.weight"] = converted["decoder.tok.weight"]

    return converted


def load_reference_weights(
    model: units.Whisper, reference: WhisperForConditionalGeneration
) -> None:
    """
    transformers の Whisper の重みを, このパッケージのモデルに読み込む関数

    Parameters
    ----------
    model: units.Whisper
        重みを読み込むモデル
    reference: WhisperForConditionalGeneration
        重みの元になる transformers のモデル

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        読めなかった重みがモデルに残る場合
    """
    converted = convert_state_dict(reference.state_dict())
    result = model.load_state_dict(converted, strict=False)

    # 前処理の値 (窓とメルのフィルタ) の他に, 読めない重みが無いことの確認
    missing = [
        key for key in result.missing_keys if not key.startswith("frontend.")
    ]
    if missing or result.unexpected_keys:
        raise ValueError(
            "重みを読めませんでした. "
            f"足りない重み: {missing}, 余った重み: {result.unexpected_keys}"
        )


def build_whisper(size: str, load_weights: bool = True) -> units.Whisper:
    """
    公開されている大きさの Whisper を組み立てる関数

    Parameters
    ----------
    size: str
        大きさの名前 (SIZES のキー)
    load_weights: bool = True
        公開されている重みを読むか, False の場合は乱数の初期値のまま

    Returns
    ----------
    model: units.Whisper
        評価モードにしたモデル

    Raises
    ----------
    ValueError
        大きさの名前が SIZES に無い場合
    """
    if size not in SIZES:
        raise ValueError(
            f"大きさ {size} はありません. 選べるのは {list(SIZES)} です."
        )
    dims = {key: value for key, value in SIZES[size].items() if key != "hub"}
    model = units.Whisper(**dims)

    # 公開されている重みを transformers で取得して読み込み
    if load_weights:
        reference = WhisperForConditionalGeneration.from_pretrained(
            SIZES[size]["hub"]
        )
        load_reference_weights(model, reference)
    model.eval()

    return model

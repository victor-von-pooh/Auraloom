import re
from typing import Optional

import torch
from transformers import HubertModel

from sonalith.hubert import units

# 名前ごとの値 (Hugging Face で公開されている重みの名前と形)
SIZES = {
    "ja-base": {
        "hub": "reazon-research/japanese-hubert-base-k2", "channels": 512,
        "d_model": 768, "heads": 12, "d_hidden": 3072, "layers": 12
    }
}

# transformers の HuBERT の重みの名前から, このパッケージの名前への
# 付け替え (上から見て最初に当たった 1 つを使う)
LAYER = r"encoder\.layers\.(\d+)\."
REMAP = [
    (r"feature_extractor\.conv_layers\.0\.conv\.", "extractor.conv0."),
    (r"feature_extractor\.conv_layers\.0\.layer_norm\.", "extractor.norm."),
    (r"feature_projection\.layer_norm\.", "projection.norm."),
    (r"feature_projection\.projection\.", "projection.proj."),
    (r"encoder\.pos_conv_embed\.conv\.bias", "encoder.pos.conv.bias"),
    (r"encoder\.layer_norm\.", "encoder.norm."),
    (LAYER + r"attention\.(q|k|v|out)_proj\.", r"encoder.layers.\1.attn.\2."),
    (LAYER + r"layer_norm\.", r"encoder.layers.\1.norm1."),
    (LAYER + r"feed_forward\.intermediate_dense\.",
     r"encoder.layers.\1.mlp.fc1."),
    (LAYER + r"feed_forward\.output_dense\.", r"encoder.layers.\1.mlp.fc2."),
    (LAYER + r"final_layer_norm\.", r"encoder.layers.\1.norm2.")
]

# 2 つ目以降の畳み込みの名前 (番号が 1 つずれる)
CONV = r"feature_extractor\.conv_layers\.(\d+)\.conv\.weight"

# 位置を表す畳み込みの重み. 大きさと向きに分けて保存されている
POSITION = "encoder.pos_conv_embed.conv.parametrizations.weight."

# 学習のときだけ使う重み (隠した位置に入れる値)
UNUSED = ["masked_spec_embed"]


def convert_key(key: str) -> Optional[str]:
    """
    transformers の重みの名前を, このパッケージの名前に付け替える関数

    Parameters
    ----------
    key: str
        transformers の HuBERT の state_dict のキー

    Returns
    ----------
    converted: Optional[str]
        付け替えた後のキー, 当てはまる付け替えが無い場合は None
    """
    for pattern, replacement in REMAP:
        match = re.match(pattern, key)
        if match is not None:
            converted = match.expand(replacement) + key[match.end():]
            return converted

    # 2 つ目以降の畳み込み
    match = re.fullmatch(CONV, key)
    if match is not None:
        converted = f"extractor.convs.{int(match.group(1)) - 1}.weight"
        return converted

    return None


def convert_state_dict(state: dict) -> dict:
    """
    transformers の HuBERT の重みを, このパッケージの形に変える関数

    Parameters
    ----------
    state: dict
        transformers の HuBERT の state_dict

    Returns
    ----------
    converted: dict
        このパッケージの Hubert の state_dict

    Raises
    ----------
    ValueError
        付け替えが当てはまらない重みがある場合
    """
    converted = {}
    unknown = []
    for key, value in state.items():
        if key in UNUSED or key.startswith(POSITION):
            continue
        name = convert_key(key)
        if name is None:
            unknown.append(key)
            continue
        converted[name] = value.to(torch.float32)
    if unknown:
        raise ValueError(f"読み方の分からない重みがあります: {unknown}")

    # 位置を表す畳み込みの重みを, 大きさと向きから組み立てる
    magnitude = state[POSITION + "original0"].to(torch.float32)
    direction = state[POSITION + "original1"].to(torch.float32)
    norm = direction.norm(dim=(0, 1), keepdim=True)
    converted["encoder.pos.conv.weight"] = magnitude * direction / norm

    return converted


def load_reference_weights(
    model: units.Hubert, reference: HubertModel
) -> None:
    """
    transformers の HuBERT の重みを, このパッケージのモデルに読み込む関数

    Parameters
    ----------
    model: units.Hubert
        重みを読み込むモデル
    reference: HubertModel
        重みの元になる transformers のモデル

    Returns
    ----------
    None
    """
    converted = convert_state_dict(reference.state_dict())
    model.load_state_dict(converted, strict=True)


def build_hubert(name: str, load_weights: bool = True) -> units.Hubert:
    """
    公開されている HuBERT を組み立てる関数

    Parameters
    ----------
    name: str
        名前 (SIZES のキー)
    load_weights: bool = True
        公開されている重みを読むか, False の場合は乱数の初期値のまま

    Returns
    ----------
    model: units.Hubert
        評価モードにしたモデル

    Raises
    ----------
    ValueError
        名前が SIZES に無い場合
    """
    if name not in SIZES:
        raise ValueError(
            f"名前 {name} はありません. 選べるのは {list(SIZES)} です."
        )
    dims = {key: value for key, value in SIZES[name].items() if key != "hub"}
    model = units.Hubert(**dims)
    if load_weights:
        reference = HubertModel.from_pretrained(SIZES[name]["hub"])
        load_reference_weights(model, reference)
    model.eval()

    return model

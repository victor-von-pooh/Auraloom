import torch

from sonalith.whisper import units

# 言語と作業を伝える最初のトークンの並び ({language} は言語の記号)
PREFIX = [
    "<|startoftranscript|>", "<|{language}|>", "<|transcribe|>",
    "<|notimestamps|>"
]


def pad_or_trim(waveform: torch.Tensor) -> torch.Tensor:
    """
    波形を Whisper の入力の長さ (30 秒) にそろえる関数

    Parameters
    ----------
    waveform: torch.Tensor
        (バッチ, サンプル数) の 16 kHz の波形

    Returns
    ----------
    fixed: torch.Tensor
        (バッチ, 480000) の波形. 短ければ後ろを 0 で埋め, 長ければ切る
    """
    length = waveform.shape[-1]
    if length >= units.N_SAMPLES:
        fixed = waveform[..., :units.N_SAMPLES]
        return fixed
    fixed = waveform.new_zeros(*waveform.shape[:-1], units.N_SAMPLES)
    fixed[..., :length] = waveform

    return fixed


def greedy_decode(
    model: units.Whisper, waveform: torch.Tensor, prefix: list[int],
    eot: int, max_tokens: int = 224
) -> list[int]:
    """
    スコアが最大のトークンを 1 つずつ選んで書き起こす関数

    Encoder は 1 回だけ計算し, Decoder だけを繰り返し計算する

    Parameters
    ----------
    model: units.Whisper
        Whisper のモデル
    waveform: torch.Tensor
        (1, 480000) の 16 kHz の波形
    prefix: list[int]
        最初に与えるトークンの番号
    eot: int
        終わりを表すトークンの番号
    max_tokens: int = 224
        生成するトークンの数の上限

    Returns
    ----------
    generated: list[int]
        生成したトークンの番号 (prefix と終わりのトークンは含まない)
    """
    generated = []
    with torch.no_grad():
        # 音声の表現の計算
        memory = model.encode(waveform)
        tokens = torch.tensor([prefix], device=waveform.device)

        # 終わりのトークンが出るまで 1 つずつ追加
        for _ in range(max_tokens):
            logits = model.decoder(tokens, memory)
            token = int(logits[0, -1].argmax())
            if token == eot:
                break
            generated.append(token)
            step = torch.tensor([[token]], device=waveform.device)
            tokens = torch.cat([tokens, step], dim=1)

    return generated


def transcribe(
    model: units.Whisper, waveform: torch.Tensor, tokenizer,
    language: str = "ja", max_tokens: int = 224
) -> str:
    """
    30 秒までの波形を文字に書き起こす関数

    Parameters
    ----------
    model: units.Whisper
        Whisper のモデル
    waveform: torch.Tensor
        (サンプル数,) か (1, サンプル数) の 16 kHz の波形
    tokenizer
        transformers の WhisperTokenizer
    language: str = "ja"
        言語の記号
    max_tokens: int = 224
        生成するトークンの数の上限

    Returns
    ----------
    text: str
        書き起こした文字
    """
    # 波形の形と長さの調整
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    fixed = pad_or_trim(waveform)

    # 最初のトークンを作って生成
    names = [name.format(language=language) for name in PREFIX]
    prefix = tokenizer.convert_tokens_to_ids(names)
    generated = greedy_decode(
        model, fixed, prefix, tokenizer.eos_token_id, max_tokens
    )
    text = tokenizer.decode(generated)

    return text

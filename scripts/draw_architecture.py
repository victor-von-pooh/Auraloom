"""Sonalith のアーキテクチャの図を描くスクリプト

図は docs/architecture.png に書き出す. アーキテクチャの案を変えたら,
このスクリプトを直して流し直す

    uv run python scripts/draw_architecture.py
"""

import pathlib

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyBboxPatch

# 図の書き出し先
OUTPUT = pathlib.Path(__file__).parents[1] / "docs" / "architecture.png"

# 箱の色
PINK = "#fbdde0"
ORANGE = "#fde3c4"
BLUE = "#c9e7f5"
GREEN = "#cfe9d4"
YELLOW = "#f2f3c6"
PURPLE = "#dcdcf0"
GRAY = "#f1f1f1"
DARK_GRAY = "#e4e4e4"

# 線と文字の色 (決まっている部分, 決まっていない部分, 取り出す層の候補)
INK = "#1a1a1a"
UNDECIDED = "#777777"
CANDIDATE = "#b04a4a"

# 3 つの列と, 図の中央の横の位置
X_CONTENT = 3.4
X_STYLE = 9.2
X_MEASURE = 15.0
X_CENTER = 9.2

# 箱の幅と高さ
WIDTH = 3.0
HEIGHT = 0.72


def draw_box(
    axis: Axes, x: float, y: float, width: float, height: float, text: str,
    color: str, dashed: bool = False, size: float = 13, zorder: int = 3
) -> None:
    """
    角の丸い箱と, その中の文字を描く関数

    Parameters
    ----------
    axis: Axes
        描く先
    x: float
        箱の中央の横の位置
    y: float
        箱の下の端の縦の位置
    width: float
        箱の幅
    height: float
        箱の高さ
    text: str
        箱の中の文字, 空の場合は描かない
    color: str
        箱の色
    dashed: bool = False
        決まっていない部分として, 点線で描くか
    size: float = 13
        文字の大きさ
    zorder: int = 3
        重ねる順番

    Returns
    ----------
    None
    """
    patch = FancyBboxPatch(
        (x - width / 2, y), width, height,
        boxstyle="round,pad=0,rounding_size=0.12", facecolor=color,
        edgecolor=UNDECIDED if dashed else INK, linewidth=2.2,
        linestyle="--" if dashed else "-", zorder=zorder
    )
    axis.add_patch(patch)
    if text:
        axis.text(
            x, y + height / 2, text, ha="center", va="center", fontsize=size,
            color="#555555" if dashed else INK, zorder=zorder + 1
        )


def draw_line(
    axis: Axes, xs: list[float], ys: list[float], color: str = INK,
    dashed: bool = False
) -> None:
    """
    折れ線を描く関数

    Parameters
    ----------
    axis: Axes
        描く先
    xs: list[float]
        点の横の位置
    ys: list[float]
        点の縦の位置
    color: str = INK
        線の色
    dashed: bool = False
        点線で描くか

    Returns
    ----------
    None
    """
    axis.plot(
        xs, ys, color=color, linewidth=2, linestyle="--" if dashed else "-",
        zorder=2
    )


def draw_arrow(
    axis: Axes, start: tuple[float, float], end: tuple[float, float],
    color: str = INK, dashed: bool = False
) -> None:
    """
    矢印を描く関数

    Parameters
    ----------
    axis: Axes
        描く先
    start: tuple[float, float]
        始点の位置
    end: tuple[float, float]
        終点の位置
    color: str = INK
        線の色
    dashed: bool = False
        点線で描くか

    Returns
    ----------
    None
    """
    axis.annotate(
        "", xy=end, xytext=start, zorder=2,
        arrowprops={
            "arrowstyle": "-|>", "lw": 2, "color": color,
            "ls": "--" if dashed else "-", "shrinkA": 0, "shrinkB": 0,
            "mutation_scale": 14
        }
    )


def draw_position(axis: Axes, x: float, y: float) -> None:
    """
    位置の情報を足す印 (波の丸と, 足し算の丸) を描く関数

    Parameters
    ----------
    axis: Axes
        描く先
    x: float
        足し算の丸の横の位置
    y: float
        足し算の丸の縦の位置

    Returns
    ----------
    None
    """
    # 足し算の丸
    axis.add_patch(
        Circle((x, y), 0.22, facecolor="white", edgecolor=INK, linewidth=2,
               zorder=4)
    )
    axis.text(x, y - 0.02, "+", ha="center", va="center", fontsize=14,
              zorder=5)

    # 波の丸
    axis.add_patch(
        Circle((x - 1.0, y), 0.36, facecolor="white", edgecolor=INK,
               linewidth=2, zorder=4)
    )
    phase = np.linspace(-np.pi, np.pi, 50)
    axis.plot(
        x - 1.0 + 0.24 * phase / np.pi, y + 0.13 * np.sin(phase), color=INK,
        linewidth=1.8, zorder=5
    )
    draw_line(axis, [x - 0.64, x - 0.22], [y, y])
    axis.text(x - 1.48, y, "位置", ha="right", va="center", fontsize=10.5)


def draw_transformer(
    axis: Axes, x: float, first: str, second: str, count: str, name: str
) -> None:
    """
    Transformer の層を積んだ Encoder の列を描く関数

    Parameters
    ----------
    axis: Axes
        描く先
    x: float
        列の中央の横の位置
    first: str
        入力に最も近い箱の文字
    second: str
        その次の箱の文字
    count: str
        層を繰り返す数を表す文字
    name: str
        Encoder の名前

    Returns
    ----------
    None
    """
    # 枠と名前
    draw_box(axis, x, 2.4, 4.5, 8.2, "", GRAY, zorder=1)
    axis.text(
        x, 1.95, name, ha="center", va="center", fontsize=11.5,
        color="#444444", zorder=6,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2}
    )
    draw_arrow(axis, (x, 1.5), (x, 2.8))

    # 層に入れる前の部分
    draw_box(axis, x, 2.8, WIDTH, HEIGHT, first, PINK)
    draw_arrow(axis, (x, 2.8 + HEIGHT), (x, 3.95))
    draw_box(axis, x, 3.95, WIDTH, HEIGHT, second, PINK)
    draw_line(axis, [x, x], [3.95 + HEIGHT, 5.3])
    draw_position(axis, x, 5.3)
    draw_arrow(axis, (x, 5.52), (x, 6.5))

    # 層の中身
    draw_box(axis, x, 6.1, 3.7, 4.0, "", DARK_GRAY, zorder=2)
    draw_box(axis, x, 6.5, WIDTH, 0.9, "Self-Attention", ORANGE)
    draw_box(axis, x, 7.4, WIDTH, 0.5, "Add & Norm", YELLOW, size=11)
    draw_arrow(axis, (x, 7.9), (x, 8.4))
    draw_box(axis, x, 8.4, WIDTH, 0.9, "Feed Forward", BLUE)
    draw_box(axis, x, 9.3, WIDTH, 0.5, "Add & Norm", YELLOW, size=11)
    axis.text(x - 2.3, 8.1, count, ha="right", va="center", fontsize=13)

    # 潜在表現へ
    draw_arrow(axis, (x, 9.8), (x, 12.5))


def draw_measures(axis: Axes) -> None:
    """
    学習しない計測の列を描く関数

    Parameters
    ----------
    axis: Axes
        描く先

    Returns
    ----------
    None
    """
    x = X_MEASURE

    # 枠と名前
    draw_box(axis, x, 2.4, 4.0, 6.0, "", GRAY, zorder=1)
    axis.text(
        x, 1.95, "計測 (学習しない)", ha="center", va="center",
        fontsize=11.5, color="#444444", zorder=6,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2}
    )
    draw_arrow(axis, (x, 1.5), (x, 3.0))

    # 計測の箱. 最後の 1 つは, まだ入れていないもの
    draw_box(axis, x, 3.0, WIDTH + 0.3, HEIGHT, "高さ (基本周波数)", GREEN,
             size=12)
    draw_box(axis, x, 4.15, WIDTH + 0.3, HEIGHT, "フォルマント", GREEN,
             size=12)
    draw_box(axis, x, 5.3, WIDTH + 0.3, HEIGHT, "声質", GREEN, size=12)
    draw_box(axis, x, 6.45, WIDTH + 0.3, HEIGHT, "間・リズム ?", "white",
             dashed=True, size=12)
    for offset in [0.0, 0.25, 0.5]:
        axis.add_patch(
            Circle((x, 7.45 + offset), 0.045, facecolor=UNDECIDED,
                   edgecolor="none", zorder=4)
        )

    # 発話の中で値をそろえてから, 潜在表現へ
    draw_arrow(axis, (x, 8.4), (x, 9.3))
    draw_box(axis, x, 9.3, WIDTH + 0.3, HEIGHT, "発話の中でそろえる", YELLOW,
             size=12)
    draw_arrow(axis, (x, 9.3 + HEIGHT), (x, 12.5))


def draw_candidate(
    axis: Axes, x_from: float, x_to: float, y: float, text: str
) -> None:
    """
    途中の層から, 隣の観点へ取り出す候補の経路を描く関数

    Parameters
    ----------
    axis: Axes
        描く先
    x_from: float
        取り出す元の列の中央の横の位置
    x_to: float
        渡す先の列の中央の横の位置
    y: float
        取り出す層の縦の位置
    text: str
        経路に添える文字

    Returns
    ----------
    None
    """
    turn = x_from + 2.45
    draw_line(
        axis, [x_from + 1.85, turn, turn, x_to - 0.9], [y, y, 11.2, 11.2],
        color=CANDIDATE, dashed=True
    )
    draw_arrow(axis, (x_to - 0.9, 11.2), (x_to - 0.9, 12.5),
               color=CANDIDATE, dashed=True)
    axis.text(turn + 0.15, 10.9, text, ha="left", va="center", fontsize=10,
              color=CANDIDATE)


def draw_latent(axis: Axes) -> None:
    """
    潜在表現と, その上の統合を描く関数

    Parameters
    ----------
    axis: Axes
        描く先

    Returns
    ----------
    None
    """
    # 潜在表現. 観点ごとに分けて持つ
    draw_box(axis, X_CENTER, 12.2, 16.3, 2.15, "", PURPLE, zorder=1)
    axis.text(
        X_CENTER, 14.02,
        "潜在表現   観点ごとに分けて持つ. 20 ミリ秒ごとにそろえる",
        ha="center", va="center", fontsize=12.5
    )
    draw_box(axis, X_CONTENT, 12.5, 4.2, 1.1,
             "意味として持つ\n内容, 質問, 強調, 間", "white", size=11.5)
    draw_box(axis, X_STYLE, 12.5, 4.2, 1.1,
             "値として持つ (声と混ざる)\n声, 高さ, 内容の一部", "white",
             size=11.5)
    draw_box(axis, X_MEASURE, 12.5, 4.2, 1.1,
             "値として持つ\n高さ, 発音, 声質", "white", size=11.5)

    # 統合. 方法は決まっていない
    draw_arrow(axis, (X_CENTER, 14.35), (X_CENTER, 15.1))
    draw_box(
        axis, X_CENTER, 15.1, 8.4, 0.9,
        "統合 (未定)   タスクごとの重み付け / 射影 ?", "white", dashed=True,
        size=12.5
    )
    draw_line(axis, [X_CENTER, X_CENTER], [16.0, 16.45])
    draw_line(axis, [X_CONTENT, X_MEASURE], [16.45, 16.45])


def draw_exit(
    axis: Axes, x: float, text: str, color: str, task: str,
    dashed: bool = False
) -> None:
    """
    出口 (タスクごとに潜在表現を読む部分) を描く関数

    Parameters
    ----------
    axis: Axes
        描く先
    x: float
        出口の中央の横の位置
    text: str
        出口の箱の文字
    color: str
        出口の箱の色
    task: str
        出口の先のタスクの名前
    dashed: bool = False
        決まっていない部分として, 点線で描くか

    Returns
    ----------
    None
    """
    line_color = UNDECIDED if dashed else INK
    draw_arrow(axis, (x, 16.45), (x, 17.0), color=line_color, dashed=dashed)
    draw_box(axis, x, 17.0, 3.6, 0.8, text, color, dashed=dashed, size=12.5)
    draw_arrow(axis, (x, 17.8), (x, 18.4), color=line_color, dashed=dashed)
    axis.text(x, 18.75, task, ha="center", va="center", fontsize=14,
              color="#555555" if dashed else INK)


def main() -> None:
    """
    図を描いて, 書き出す関数

    Returns
    ----------
    None
    """
    plt.rcParams["font.family"] = "Hiragino Sans"
    figure, axis = plt.subplots(figsize=(12.1, 13.2))
    axis.set_xlim(0, 17.6)
    axis.set_ylim(0, 19.2)
    axis.axis("off")

    # 入力
    axis.text(X_CENTER, 0.45, "音声 (波形)", ha="center", va="center",
              fontsize=15)
    draw_line(axis, [X_CENTER, X_CENTER], [0.8, 1.5])
    draw_line(axis, [X_CONTENT, X_MEASURE], [1.5, 1.5])

    # 3 つの Encoder
    draw_transformer(axis, X_CONTENT, "Log-Mel", "Conv × 2", "32 ×",
                     "Whisper の Encoder")
    draw_transformer(axis, X_STYLE, "Conv × 7", "射影", "12 ×",
                     "日本語の HuBERT")
    draw_measures(axis)

    # どの層を取り出すか
    axis.text(X_CONTENT + 0.2, 11.55, "後ろの層", ha="left", va="center",
              fontsize=11)
    axis.text(X_STYLE + 0.2, 11.85, "どの層 ?", ha="left", va="center",
              fontsize=11, color="#555555")
    draw_candidate(axis, X_CONTENT, X_STYLE, 8.1, "中ほどの層 (値) ?")
    draw_candidate(axis, X_STYLE, X_MEASURE, 6.3, "入力に近い層 ?")

    # 潜在表現, 統合, 出口
    draw_latent(axis)
    draw_exit(axis, X_CONTENT, "Whisper の Decoder", ORANGE, "書き起こし")
    draw_exit(axis, X_STYLE, "小さな分類器", BLUE, "感情・調子 など")
    draw_exit(axis, X_MEASURE, "LLM への射影 ?", "white", "音声理解 (将来)",
              dashed=True)

    figure.savefig(OUTPUT, dpi=160, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()

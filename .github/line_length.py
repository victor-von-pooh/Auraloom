"""
Python のコードが 1 行 79 文字以内であることを確かめるスクリプト

日本語も 1 文字と数える. 超えた行を「パス:行番号」で出して失敗する.
手元では次のように確かめられる
    uv run python .github/line_length.py
"""

import pathlib
import sys

LIMIT = 79
DIRECTORIES = ["src", "tests", "scripts", ".github"]


def find_long_lines(root: pathlib.Path) -> list[str]:
    """
    文字数の上限を超えた行を探す関数

    Parameters
    ----------
    root: pathlib.Path
        リポジトリの一番上のディレクトリ

    Returns
    ----------
    long_lines: list[str]
        上限を超えた行の「パス:行番号」の一覧
    """
    long_lines = []
    for directory in DIRECTORIES:
        for path in sorted((root / directory).rglob("*.py")):
            # 日本語も 1 文字と数えて比較
            text = path.read_text(encoding="utf-8")
            name = path.relative_to(root)
            for number, line in enumerate(text.splitlines(), 1):
                if len(line) > LIMIT:
                    long_lines.append(f"{name}:{number}")

    return long_lines


def main() -> int:
    """
    上限を超えた行を出して終了コードを決める関数

    Parameters
    ----------
    None

    Returns
    ----------
    code: int
        上限を超えた行があれば 1, 無ければ 0
    """
    root = pathlib.Path(__file__).resolve().parent.parent
    long_lines = find_long_lines(root)

    # 超えた行の出力
    for long_line in long_lines:
        print(long_line)
    code = 1 if long_lines else 0

    return code


if __name__ == "__main__":
    sys.exit(main())

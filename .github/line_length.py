"""Python のコードが 1 行 79 文字以内であることを確かめるスクリプト.

日本語も 1 文字と数える. 超えた行を「パス:行番号」で出して失敗する.
手元では次のように確かめられる
    uv run python .github/line_length.py
"""

import pathlib
import sys

LIMIT = 79
DIRECTORIES = ["src", "tests", "scripts", ".github"]

root = pathlib.Path(__file__).resolve().parent.parent
long = [
    f"{path.relative_to(root)}:{number}"
    for directory in DIRECTORIES
    for path in sorted((root / directory).rglob("*.py"))
    for number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    )
    if len(line) > LIMIT
]
print("\n".join(long))
sys.exit(1 if long else 0)

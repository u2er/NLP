import argparse
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Iterator

from pymorphy3 import MorphAnalyzer
from pymorphy3.analyzer import Parse
from razdel import sentenize, tokenize


DEFAULT_INPUT = Path(__file__).resolve().with_name("input.txt")
PARTS_OF_SPEECH = {"NOUN", "ADJF"}
BASE_CASES = {"gen2": "gent", "acc2": "accs", "loc2": "loct"}


def agree(left: Parse, right: Parse) -> bool:
    first, second = left.tag, right.tag
    if first.number != second.number:
        return False
    if BASE_CASES.get(first.case, first.case) != BASE_CASES.get(second.case, second.case):
        return False

    if first.number == "plur" and (first.gender is None or second.gender is None):
        return True
    return first.gender == second.gender


def find_pairs(text: str, morph: MorphAnalyzer) -> Iterator[tuple[str, str]]:
    @lru_cache(maxsize=4096)
    def analyses(word: str) -> tuple[Parse, ...]:
        return tuple(
            variant
            for variant in morph.parse(word)
            if variant.tag.POS in PARTS_OF_SPEECH
        )

    for sentence in sentenize(text):
        tokens = (token.text.lower() for token in tokenize(sentence.text))
        for first, second in pairwise(map(analyses, tokens)):
            compatible = (
                (left, right)
                for left in first
                for right in second
                if agree(left, right)
            )
            best = max(
                compatible,
                key=lambda pair: pair[0].score * pair[1].score,
                default=None,
            )
            if best is not None:
                left, right = best
                yield left.normal_form, right.normal_form


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Поиск пар соседних слов с совпадающими грамматическими признаками."
    )
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help="путь к тексту в UTF-8 ({путь-до-скрипта}/input.txt по умолчанию)",
    )
    args = parser.parse_args()

    try:
        text = args.file.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        parser.exit(1, f"Не удалось прочитать файл «{args.file}»: {error}\n")

    for first, second in find_pairs(text, MorphAnalyzer(lang="ru")):
        print(first, second)


if __name__ == "__main__":
    main()

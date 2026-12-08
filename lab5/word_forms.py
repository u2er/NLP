from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class WordForm:
    lemma: str
    signature: tuple
    is_content: bool


class RussianWordForms:
    def __init__(self):
        import pymorphy3

        self.morph = pymorphy3.MorphAnalyzer(lang="ru")

    @lru_cache(maxsize=50000)
    def get(self, word: str) -> tuple[WordForm, ...]:
        if not word or not all("а" <= c <= "я" or c == "ё" for c in word):
            return ()

        if not self.morph.word_is_known(word):
            return ()

        result = []

        for parse in self.morph.parse(word):
            if not parse.is_known:
                continue

            tag = parse.tag

            signature = (
                tag.POS,
                tag.case,
                tag.number,
                tag.gender if tag.number != "plur" else None,
                tag.person,
                tag.tense,
                tag.mood,
            )

            is_content = tag.POS in {
                "NOUN",
                "ADJF",
                "ADJS",
                "VERB",
                "INFN",
            } and not tag.grammemes.intersection(
                {"Apro", "Anum", "Name", "Surn", "Patr", "Geox", "Orgn"}
            )

            form = WordForm(parse.normal_form, signature, is_content)

            if form not in result:
                result.append(form)

        return tuple(result)

    @lru_cache(maxsize=10000)
    def has_longer_form(self, word: str) -> bool:
        return any(
            len(known_word) > len(word)
            for known_word, *_ in self.morph.dictionary.iter_known_words(prefix=word)
        )

from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import re

import torch


RUSSIAN = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
PROPER = {"Name", "Surn", "Patr", "Geox", "Orgn", "Abbr"}
GENERIC = set(
    "часть вид тип случай раз результат процесс способ момент пример образ течение количество отношение наличие отсутствие возможность условие уровень значение состояние система помощь основа связь счёт рамка путь ход абзац предложение ответ текст".split()
)


@dataclass(frozen=True)
class NounForm:
    word: str
    lemma: str
    case: str | None
    number: str | None
    gender: str | None
    animacy: str | None
    frequency: float

    @property
    def signature(self):
        return self.case, self.number, self.gender, self.animacy


class NounLexicon:
    def __init__(
        self, size=40000, min_frequency=3.0, *, entries=None, cache_dir=Path("results/cache")
    ):
        import pymorphy3
        from wordfreq import zipf_frequency

        self.morph = pymorphy3.MorphAnalyzer(lang="ru")
        self.frequency = lambda word: zipf_frequency(word, "ru")
        self.entries = (
            list(entries) if entries is not None else self._load(size, min_frequency, cache_dir)
        )
        self.groups = defaultdict(list)

        for i, form in enumerate(self.entries):
            self.groups[form.signature].append(i)

        self.features = torch.tensor(
            [[float(c in set(form.word)) for c in RUSSIAN] for form in self.entries],
            dtype=torch.float32,
        ).reshape(-1, len(RUSSIAN))

        self.sizes = self.features.sum(-1)
        self._device = None

    @staticmethod
    def _record(parse, frequency):
        tag = parse.tag

        return NounForm(
            parse.word, parse.normal_form, tag.case, tag.number, tag.gender, tag.animacy, frequency
        )

    @staticmethod
    def _valid(parse):
        return (
            parse.is_known
            and parse.tag.POS == "NOUN"
            and not parse.tag.grammemes.intersection(PROPER)
            and all(c in RUSSIAN for c in parse.word)
        )

    def _load(self, size, minimum, cache_dir):
        from importlib.metadata import version
        from wordfreq import top_n_list

        metadata = {
            "size": size,
            "minimum": minimum,
            "schema": 2,
            "dictionary": version("pymorphy3-dicts-ru"),
            "wordfreq": version("wordfreq"),
        }

        path = Path(cache_dir) / f"anchor_nouns_{size}_{minimum:g}.json"

        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))

            if data.get("metadata") == metadata:
                return [NounForm(**entry) for entry in data["entries"]]

        lemmas = {}

        for word in top_n_list("ru", size):
            if not all(c in RUSSIAN for c in word) or not self.morph.word_is_known(word):
                continue

            for parse in self.morph.parse(word):
                if self._valid(parse) and parse.normal_form not in lemmas:
                    canonical = self.morph.parse(parse.normal_form)[0]

                    if not self._valid(canonical):
                        continue

                    frequency = self.frequency(parse.normal_form)

                    if frequency >= minimum and parse.normal_form not in GENERIC:
                        lemmas[parse.normal_form] = (parse, frequency)

        entries = {}

        for parse, frequency in lemmas.values():
            for form in parse.lexeme:
                if self._valid(form):
                    record = self._record(form, frequency)
                    entries[(record.word, record.lemma, record.signature)] = record

        result = sorted(entries.values(), key=lambda f: (f.word, f.lemma, str(f.signature)))
        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(
            json.dumps(
                {"metadata": metadata, "entries": [asdict(e) for e in result]}, ensure_ascii=False
            ),
            encoding="utf-8",
        )

        return result

    @lru_cache(maxsize=20000)
    def noun(self, word):
        word = word.lower()

        if not word or not all(c in RUSSIAN for c in word) or not self.morph.word_is_known(word):
            return None

        parse = self.morph.parse(word)[0]

        if not self._valid(parse):
            return None

        return self._record(parse, self.frequency(parse.normal_form))

    def topic_lemmas(self, text):
        return {
            form.lemma
            for word in re.findall(r"[а-яё]+", text.lower())
            if (form := self.noun(word)) is not None
        }

    @lru_cache(maxsize=10000)
    def noun_in_context(self, word, previous=""):
        source = self.noun(word)

        if source is None or not previous:
            return source

        cases = {
            "из": "gent",
            "для": "gent",
            "от": "gent",
            "без": "gent",
            "у": "gent",
            "к": "datv",
            "о": "loct",
            "об": "loct",
            "при": "loct",
            "над": "ablt",
            "перед": "ablt",
        }

        adjectives = [p.tag for p in self.morph.parse(previous) if p.tag.POS == "ADJF"]

        for parse in self.morph.parse(word.lower()):
            if not self._valid(parse):
                continue

            tag = parse.tag

            if previous in cases and tag.case == cases[previous]:
                return self._record(parse, source.frequency)

            if adjectives and any(
                t.case == tag.case
                and t.number == tag.number
                and (tag.number == "plur" or t.gender == tag.gender)
                for t in adjectives
            ):
                return self._record(parse, source.frequency)

        return source

    @staticmethod
    def importance(form, topics, seen):
        base = 0.2 if form.lemma in GENERIC else 0.6
        rarity = max(0, min(0.15, (4.5 - form.frequency) * 0.06))

        return min(1.0, base + rarity + 0.35 * (form.lemma in topics) + 0.1 * (seen > 0))

    def nearest(self, source, *, device, limit, min_similarity, preferred=None):
        if self._device != device:
            self._features = self.features.to(device)
            self._sizes = self.sizes.to(device)
            self._device = device

        indices = [
            i
            for i in self.groups.get(source.signature, ())
            if self.entries[i].lemma != source.lemma
            and (preferred is None or self.entries[i].lemma == preferred)
        ]

        if not indices:
            return []

        ids = torch.tensor(indices, device=device)
        chars = set(source.word)
        query = torch.tensor([float(c in chars) for c in RUSSIAN], device=device)
        intersections = self._features[ids] @ query
        similarities = intersections / (self._sizes[ids] + len(chars) - intersections).clamp_min(1)
        valid = similarities >= min_similarity
        tie_break = torch.tensor([self.entries[i].frequency for i in indices], device=device) * 1e-6
        ranked = (similarities + tie_break).masked_fill(~valid, -torch.inf)
        values, positions = ranked.topk(min(limit, len(indices)))

        return [
            (self.entries[indices[pos]], float(similarities[pos]))
            for pos, value in zip(positions.tolist(), values.tolist())
            if value != -float("inf")
        ]

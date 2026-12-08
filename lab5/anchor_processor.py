from collections import Counter
from contextlib import contextmanager
import copy
from dataclasses import asdict, dataclass
import math
import random
import re
import unicodedata

import torch
from transformers import LogitsProcessor

from anchor_lexicon import NounLexicon, RUSSIAN


WORD = re.compile(r"^(\s*)([а-яёА-ЯЁ]+)(.*)$", re.S)


@dataclass(frozen=True)
class AnchorConfig:
    trigger_probability: float = 1.0
    num_candidates: int = 2
    mode: str = "leader"
    strength: float = 0.8
    min_similarity: float = 0.45

    min_word_letters: int = 4
    lookahead_tokens: int = 8
    max_word_tokens: int = 8

    cooldown_words: int = 1
    max_per_sentence: int = 2
    max_replacements: int = 6
    min_importance: float = 0.5

    lexicon_size: int = 40000
    candidate_min_frequency: float = 3.0

    consistent_substitutions: bool = True
    protect_first_word: bool = True

    seed: int = 42
    trace_limit: int = 400

    def __post_init__(self):
        for key in ("trigger_probability", "min_similarity", "min_importance"):
            value = getattr(self, key)

            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{key} должно быть в [0, 1]")

        for key in (
            "num_candidates",
            "min_word_letters",
            "lookahead_tokens",
            "max_word_tokens",
            "max_per_sentence",
            "max_replacements",
            "lexicon_size",
        ):
            value = getattr(self, key)

            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} должно быть целым >= 1")

        for key in ("cooldown_words", "trace_limit"):
            value = getattr(self, key)

            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} должно быть целым >= 0")

        if self.mode not in {"add", "multiply", "jaccard", "leader"}:
            raise ValueError("Неизвестный mode")

        if (
            not math.isfinite(self.strength)
            or self.strength <= 0
            or (self.mode == "multiply" and self.strength <= 1)
        ):
            raise ValueError("Неверная strength")

        if not math.isfinite(self.candidate_min_frequency) or self.candidate_min_frequency < 0:
            raise ValueError("Неверная candidate_min_frequency")


class WordLookahead:
    def __init__(self, tokenizer, limit):
        self.tokenizer = tokenizer
        self.limit = limit
        self.cache = None
        self.model = None
        self.in_preview = False
        self.forward_calls = 0

    @contextmanager
    def attach(self, model):
        if model.training:
            raise ValueError("Для просмотра нужен model.eval()")

        self.model = model
        self.cache = None

        def capture(module, args, kwargs, output):
            if not self.in_preview:
                self.cache = output.past_key_values

        handle = model.register_forward_hook(capture, with_kwargs=True)

        try:
            yield
        finally:
            handle.remove()
            self.cache = self.model = None

    @torch.inference_mode()
    def __call__(self, input_ids, scores):
        if self.cache is None or self.model is None:
            raise RuntimeError(
                "Просмотр не подключён к модели: используйте processor.model_context(model)"
            )

        if self.cache.get_seq_length() != input_ids.shape[1]:
            raise RuntimeError("Кеш просмотра не соответствует текущему префиксу")

        fork = copy.deepcopy(self.cache)
        chosen = int(scores.argmax())
        ids = []
        self.in_preview = True

        try:
            for _ in range(self.limit):
                if chosen in self.tokenizer.all_special_ids:
                    match = WORD.fullmatch(self.tokenizer.decode(ids, skip_special_tokens=False))

                    return (
                        (match.group(1), match.group(2)) if match and not match.group(3) else None
                    )

                ids.append(chosen)
                text = self.tokenizer.decode(ids, skip_special_tokens=False)
                match = WORD.fullmatch(text)

                if match and match.group(3) and "\ufffd" not in match.group(3):
                    return match.group(1), match.group(2)

                if not match or (match.group(3) and "\ufffd" not in match.group(3)):
                    return None

                output = self.model(
                    input_ids=torch.tensor([[chosen]], device=input_ids.device),
                    past_key_values=fork,
                    use_cache=True,
                    logits_to_keep=1,
                )

                self.forward_calls += 1
                fork = output.past_key_values
                chosen = int(output.logits[0, -1].argmax())

            return None

        finally:
            self.in_preview = False


class AnchorWordsLogitsProcessor(LogitsProcessor):
    trace_kind = "words"

    def __init__(self, tokenizer, config=None, *, lexicon=None, lookahead=None):
        self.tokenizer = tokenizer
        self.config = config or AnchorConfig()
        self.lexicon = lexicon or NounLexicon(
            self.config.lexicon_size, self.config.candidate_min_frequency
        )
        self.lookahead = lookahead or WordLookahead(tokenizer, self.config.lookahead_tokens)

        self.texts = tokenizer.batch_decode(
            [[i] for i in range(max(tokenizer.get_vocab().values()) + 1)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        self._boundary_cpu = torch.tensor(
            [
                i in tokenizer.all_special_ids
                or bool(
                    text
                    and "\ufffd" not in text
                    and (
                        text[0].isspace()
                        or not (
                            text[0].isalnum()
                            or text[0] in "'’"
                            or unicodedata.category(text[0])[0] in {"M", "C"}
                            or unicodedata.category(text[0]) in {"Pc", "Pd"}
                        )
                    )
                )
                for i, text in enumerate(self.texts)
            ]
        )

        self._boundary = None
        self.prompt = ""
        self.max_new_tokens = 400
        self.reset()

    def configure_generation(self, prompt, max_new_tokens):
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens

    def model_context(self, model):
        return self.lookahead.attach(model)

    def reset(self):
        self._rng = random.Random(self.config.seed)
        self.calls = self.triggered = self.modified = self.promoted_logits = 0
        self.selected_candidates = 0
        self.skipped = Counter()
        self.trace = []
        self.replacements = []
        self.token_trace = []
        self.boundary_guards = 0
        self.nouns_seen = self.preview_words = 0
        self.bindings = {}
        self._seen = Counter()
        self._cooldown = self._in_sentence = 0
        self._active = None
        self._prompt_length = None
        self._last_length = None
        self._observed_words = 0
        self._last_replacement_end = 0
        self.actual_nouns = 0
        self._topics = self.lexicon.topic_lemmas(self.prompt)
        self._preview_start = (
            self.lookahead.forward_calls if hasattr(self.lookahead, "forward_calls") else 0
        )

    def _boundary_scores(self, scores):
        if self._boundary is None or self._boundary.device != scores.device:
            self._boundary = self._boundary_cpu.to(scores.device)

        mask = torch.zeros(scores.shape[-1], device=scores.device, dtype=torch.bool)
        mask[: len(self._boundary)] = self._boundary
        result = scores.masked_fill(~mask[None, :], -torch.inf)

        if not torch.isfinite(result).any():
            raise ValueError("Все разделители после подмены запрещены")

        self.boundary_guards += 1

        return result

    def _boost(self, scores, paths, offset):
        bonuses = {}

        for candidate in paths:
            token = candidate["token_ids"][offset]
            bonuses[token] = max(bonuses.get(token, 0), candidate["jaccard"])

        ids = torch.tensor(list(bonuses), device=scores.device)
        ids = ids[torch.isfinite(scores[0, ids])]

        if not len(ids):
            if self._active and self._active.get("committed"):
                raise ValueError("Все продолжения выбранного слова уже запрещены")

            return scores, False

        before = scores[0, ids].float()

        if self.config.mode == "leader":
            after = scores[0].max().float() + self.config.strength
            delta = after - before
        elif self.config.mode == "multiply":
            delta = torch.full_like(before, math.log(self.config.strength))
        elif self.config.mode == "jaccard":
            delta = (
                torch.tensor([bonuses[i] for i in ids.tolist()], device=scores.device)
                * self.config.strength
            )
        else:
            delta = torch.full_like(before, self.config.strength)

        result = scores.clone()
        result[0, ids] += delta.to(scores.dtype)

        if self._active and self._active.get("committed"):
            allowed = torch.zeros(scores.shape[-1], dtype=torch.bool, device=scores.device)
            allowed[ids] = True
            result.masked_fill_(~allowed[None, :], -torch.inf)

        self.promoted_logits += len(ids)

        if len(self.token_trace) < self.config.trace_limit:
            self.token_trace.append(
                {
                    "step": self.calls,
                    "offset": offset,
                    "ids": ids.tolist(),
                    "before": before.tolist(),
                    "after": result[0, ids].float().tolist(),
                }
            )

        return result, True

    def _advance(self, input_ids):
        active = self._active
        suffix = input_ids[0, active["prefix_length"] :].tolist()
        paths = [c for c in active["candidates"] if c["token_ids"][: len(suffix)] == suffix]

        if not paths:
            active["status"] = "not_selected"
            self._active = None

            return None, False

        if suffix != active["source_token_ids"][: len(suffix)]:
            active["committed"] = True

        terminal = next((c for c in paths if len(c["token_ids"]) == len(suffix)), None)

        if terminal is not None:
            active["status"] = "selected"
            active["selected"] = terminal

            self.replacements.append(
                {
                    "step": active["step"],
                    "end_step": self.calls - 1,
                    "from": active["source"],
                    "to": terminal["word"],
                    "source_lemma": active["source_lemma"],
                    "target_lemma": terminal["lemma"],
                    "jaccard": terminal["jaccard"],
                    "token_ids": suffix,
                }
            )

            self.selected_candidates += 1
            self._cooldown = self.config.cooldown_words

            self._last_replacement_end = len(
                self.tokenizer.decode(
                    input_ids[0, self._prompt_length :].tolist(), skip_special_tokens=True
                )
            )

            self._in_sentence += 1

            if self.config.consistent_substitutions:
                self.bindings[active["source_lemma"]] = terminal["lemma"]

            self._active = None

            return None, True

        return (paths, len(suffix)), False

    def _observe(self, text):
        complete = list(re.finditer(r"[а-яёА-ЯЁ]+(?=[^а-яёА-ЯЁ\ufffd])", text))

        for match in complete[self._observed_words :]:
            form = self.lexicon.noun(match.group())

            if form is None:
                continue

            seen = self._seen[form.lemma]
            self._seen[form.lemma] += 1
            self.actual_nouns += 1

            if (
                self._cooldown
                and match.end() > self._last_replacement_end
                and len(form.word) >= self.config.min_word_letters
                and self.lexicon.importance(form, self._topics, seen) >= self.config.min_importance
            ):
                self._cooldown -= 1

        self._observed_words = len(complete)

    @torch.no_grad()
    def __call__(self, input_ids, scores):
        if input_ids.shape[0] != 1 or scores.shape[0] != 1:
            raise ValueError("Режим anchors поддерживает только batch=1, num_beams=1")

        if self._last_length is not None and input_ids.shape[1] != self._last_length + 1:
            raise ValueError(
                "Нужна непрерывная генерация одной последовательности; вызовите reset()"
            )

        self.calls += 1
        self._last_length = input_ids.shape[1]

        if self._prompt_length is None:
            self._prompt_length = input_ids.shape[1]

        generated = input_ids[0, self._prompt_length :].tolist()
        actual_text = self.tokenizer.decode(generated, skip_special_tokens=True)
        self._observe(actual_text)

        if len(generated) and re.search(r"[.!?\n]", self.texts[generated[-1]]):
            self._in_sentence = 0

        if self._active is not None:
            continuation, completed = self._advance(input_ids)

            if completed:
                return self._boundary_scores(scores)

            if continuation is not None:
                result, changed = self._boost(scores, *continuation)

                if changed:
                    return result

                self._active["status"] = "blocked"
                self._active = None

                return scores

        if self.selected_candidates >= self.config.max_replacements:
            return scores

        if self._in_sentence >= self.config.max_per_sentence:
            return scores

        if self.config.protect_first_word and not actual_text.strip():
            return scores

        if self._cooldown:
            self.skipped["cooldown"] += 1

            return scores

        leader = int(scores[0].argmax())

        if leader >= len(self.texts) or leader in self.tokenizer.all_special_ids:
            return scores

        text = self.texts[leader]
        match = WORD.fullmatch(text)

        if not match or (not match.group(1) and actual_text and actual_text[-1].isalpha()):
            return scores

        if self._rng.random() >= self.config.trigger_probability:
            self.skipped["coin_miss"] += 1

            return scores

        self.triggered += 1
        preview = self.lookahead(input_ids, scores[0])

        if preview is None:
            self.skipped["incomplete_preview"] += 1

            return scores

        whitespace, word = preview
        self.preview_words += 1
        previous_words = re.findall(r"[а-яёА-ЯЁ]+", actual_text)
        previous = previous_words[-1].lower() if previous_words else ""
        source = self.lexicon.noun_in_context(word.lower(), previous)

        if source is None or len(word) < self.config.min_word_letters:
            self.skipped["not_anchor_noun"] += 1

            return scores

        self.nouns_seen += 1
        seen = self._seen[source.lemma]
        importance = self.lexicon.importance(source, self._topics, seen)

        if importance < self.config.min_importance or self._rng.random() >= importance:
            self.skipped["low_importance"] += 1

            return scores

        preferred = (
            self.bindings.get(source.lemma) if self.config.consistent_substitutions else None
        )

        if source.lemma in self.bindings.values():
            self.skipped["already_target"] += 1

            return scores

        found = self.lexicon.nearest(
            source,
            device=scores.device,
            limit=self.config.num_candidates * 12,
            min_similarity=self.config.min_similarity,
            preferred=preferred,
        )

        candidates = []
        used_lemmas = set()
        remaining = self.max_new_tokens - len(generated)

        for form, similarity in found:
            if form.lemma in used_lemmas:
                continue

            replacement = (
                form.word.upper()
                if word.isupper()
                else form.word.title()
                if word.istitle()
                else form.word
            )

            ids = self.tokenizer.encode(whitespace + replacement, add_special_tokens=False)

            if (
                not ids
                or len(ids) > self.config.max_word_tokens
                or len(ids) + 1 > remaining
                or any(i in self.tokenizer.all_special_ids for i in ids)
                or self.tokenizer.decode(ids, skip_special_tokens=False) != whitespace + replacement
                or not torch.isfinite(scores[0, ids[0]])
            ):
                continue

            candidates.append(
                {
                    "word": replacement,
                    "lemma": form.lemma,
                    "jaccard": similarity,
                    "token_ids": ids,
                    "signature": list(form.signature),
                    "frequency": form.frequency,
                }
            )

            used_lemmas.add(form.lemma)

            if len(candidates) == self.config.num_candidates:
                break

        if not candidates:
            self.skipped["no_candidates"] += 1

            return scores

        event = {
            "step": self.calls,
            "prefix_length": input_ids.shape[1],
            "source": word,
            "source_lemma": source.lemma,
            "source_signature": list(source.signature),
            "source_token_ids": self.tokenizer.encode(whitespace + word, add_special_tokens=False),
            "importance": importance,
            "topic_word": source.lemma in self._topics,
            "candidates": candidates,
            "status": "offered",
            "committed": False,
        }

        result, changed = self._boost(scores, candidates, 0)

        if changed:
            self.modified += 1

            if len(self.trace) < self.config.trace_limit:
                self.trace.append(event)

            self._active = event

        return result

    def count_selected(self, token_ids, row=0):
        for replacement in self.replacements:
            start = replacement["step"] - 1
            ids = replacement["token_ids"]

            if token_ids[start : start + len(ids)] != ids:
                raise RuntimeError("Журнал подмен не совпадает с выбранными токенами")

        if self._active is not None:
            self._active["status"] = "unfinished_at_stop"
            self._active = None

        return self.selected_candidates

    def summary(self):
        return {
            "kind": "anchor_words",
            "algorithm_version": 3,
            "config": asdict(self.config),
            "calls": self.calls,
            "triggered": self.triggered,
            "modified": self.modified,
            "promoted_logits": self.promoted_logits,
            "selected_candidates": self.selected_candidates,
            "skipped": dict(self.skipped),
            "preview_words": self.preview_words,
            "preview_forward_calls": getattr(self.lookahead, "forward_calls", 0) - self._preview_start,
            "nouns_seen": self.nouns_seen,
            "actual_nouns": self.actual_nouns,
            "boundary_guards": self.boundary_guards,
            "bindings": self.bindings,
            "replacements": self.replacements,
            "trace": self.trace,
            "token_trace": self.token_trace,
        }

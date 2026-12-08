from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import Counter, OrderedDict
import math
import random
import unicodedata

import torch
from transformers import LogitsProcessor


@dataclass(frozen=True)
class JaccardConfig:
    trigger_probability: float = 0.35
    num_candidates: int = 5
    mode: str = "add"
    strength: float = 3.0
    min_similarity: float = 0.2
    min_token_letters: int = 0
    word_starts_only: bool = False
    exclude_surface_variants: bool = False
    whole_words_only: bool = False
    match_morphology: bool = True
    content_words_only: bool = True
    skip_word_prefixes: bool = True
    leader_penalty: float = 0.0
    seed: int = 42
    trace_limit: int = 12

    def __post_init__(self):
        if not math.isfinite(self.trigger_probability) or not 0 <= self.trigger_probability <= 1:
            raise ValueError("trigger_probability должна быть в [0, 1]")

        if (
            isinstance(self.num_candidates, bool)
            or not isinstance(self.num_candidates, int)
            or self.num_candidates < 1
        ):
            raise ValueError("num_candidates должно быть целым числом >= 1")

        if self.mode not in {"add", "jaccard", "multiply", "leader"}:
            raise ValueError("mode: add, jaccard, multiply или leader")

        if not math.isfinite(self.strength) or self.strength <= 0:
            raise ValueError("strength должна быть конечной и > 0")

        if self.mode == "multiply" and self.strength <= 1:
            raise ValueError("Для multiply нужен множитель strength > 1")

        if not math.isfinite(self.min_similarity) or not 0 <= self.min_similarity <= 1:
            raise ValueError("min_similarity должна быть в [0, 1]")

        if (
            isinstance(self.min_token_letters, bool)
            or not isinstance(self.min_token_letters, int)
            or self.min_token_letters < 0
        ):
            raise ValueError("min_token_letters должно быть целым числом >= 0")

        if not math.isfinite(self.leader_penalty) or self.leader_penalty < 0:
            raise ValueError("leader_penalty должна быть конечной и >= 0")

        if not isinstance(self.trace_limit, int) or self.trace_limit < 0:
            raise ValueError("trace_limit должно быть целым числом >= 0")


def letters(text: str) -> frozenset[str]:
    if "\ufffd" in text:
        return frozenset()

    normalized = unicodedata.normalize("NFKC", text).casefold()

    return frozenset(char for char in normalized if char.isalpha())


class JaccardTwinsLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, config: JaccardConfig | None = None):
        self.config = config or JaccardConfig()
        self.tokenizer = tokenizer
        vocab = tokenizer.get_vocab()
        self.vocab_size = max(vocab.values()) + 1
        special_ids = set(tokenizer.all_special_ids)

        self.texts = tokenizer.batch_decode(
            [[i] for i in range(self.vocab_size)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        self.char_sets = [
            letters(text) if i not in special_ids else frozenset()
            for i, text in enumerate(self.texts)
        ]

        self.normalized_texts = [
            unicodedata.normalize("NFKC", text).casefold().strip() for text in self.texts
        ]

        self._surface_cases = [
            (text.strip().isupper(), text.strip().istitle(), text.strip().islower())
            for text in self.texts
        ]

        self.word_starts = [
            bool(text[:1].isspace() and normalized.isalpha())
            for text, normalized in zip(self.texts, self.normalized_texts)
        ]

        self._boundary_cpu = torch.tensor(
            [
                i in special_ids
                or bool(
                    text
                    and "\ufffd" not in text
                    and not (
                        text[0].isalnum()
                        or unicodedata.category(text[0]).startswith("M")
                        or text[0] == "_"
                    )
                )
                for i, text in enumerate(self.texts)
            ],
            dtype=torch.bool,
        )

        self._word_forms = None
        self._word_candidate_cache = OrderedDict()
        surface_ids = {}

        self._cpu_surfaces = torch.tensor(
            [surface_ids.setdefault(text, len(surface_ids)) for text in self.normalized_texts],
            dtype=torch.long,
        )

        self._cpu_word_starts = torch.tensor(self.word_starts, dtype=torch.bool)
        self._cpu_lengths = torch.tensor(
            [sum(c.isalpha() for c in text) for text in self.normalized_texts]
        )
        alphabet = sorted(set().union(*self.char_sets))
        char_ids = {char: i for i, char in enumerate(alphabet)}
        self.feature_ids = [tuple(char_ids[c] for c in sorted(chars)) for chars in self.char_sets]
        rows, columns = [], []

        for token_id, features in enumerate(self.feature_ids):
            rows.extend([token_id] * len(features))
            columns.extend(features)

        indices = torch.tensor([rows, columns], dtype=torch.long)
        self._cpu_features = torch.sparse_coo_tensor(
            indices, torch.ones(len(rows)), (self.vocab_size, len(alphabet)), check_invariants=True
        ).coalesce()
        self._cpu_sizes = torch.tensor([len(x) for x in self.char_sets], dtype=torch.float32)
        self._device_features = None
        self._device_sizes = None
        self.reset()

    def reset(self):
        self._rng = random.Random(self.config.seed)
        self.calls = 0
        self.rows_seen = 0
        self.triggered = 0
        self.modified = 0
        self.skipped = Counter()
        self.promoted_logits = 0
        self.selected_candidates = None
        self._offers = []
        self.trace = []
        self.boundary_trace = []
        self.boundary_guards = 0
        self._pending_words = []

    def _prepare(self, device):
        if self._device_features is None or self._device_features.device != device:
            self._device_features = self._cpu_features.to(device)
            self._device_sizes = self._cpu_sizes.to(device)
            self._device_surfaces = self._cpu_surfaces.to(device)
            self._device_word_starts = self._cpu_word_starts.to(device)
            self._device_lengths = self._cpu_lengths.to(device)
            self._device_boundary = self._boundary_cpu.to(device)

    def _prepare_words(self):
        if self._word_forms is None:
            from word_forms import RussianWordForms

            dictionary = RussianWordForms()
            self._word_dictionary = dictionary

            self._word_forms = [
                dictionary.get(text) if starts else ()
                for text, starts in zip(self.normalized_texts, self.word_starts)
            ]

            self._known_word_ids = [i for i, forms in enumerate(self._word_forms) if forms]

    def _word_candidates(self, leader):
        self._prepare_words()

        key = (
            leader,
            self.config.match_morphology,
            self.config.content_words_only,
            self.config.skip_word_prefixes,
        )

        if key in self._word_candidate_cache:
            self._word_candidate_cache.move_to_end(key)

            return self._word_candidate_cache[key]

        leader_forms = self._word_forms[leader]

        if self._word_block_reason(leader) is not None:
            return []

        lemmas = {form.lemma for form in leader_forms}
        signature = leader_forms[0].signature

        allowed = [
            i
            for i in self._known_word_ids
            if not lemmas.intersection(form.lemma for form in self._word_forms[i])
            and self._surface_cases[i] == self._surface_cases[leader]
            and (
                not self.config.content_words_only
                or any(form.is_content for form in self._word_forms[i])
            )
            and (
                not self.config.match_morphology
                or any(
                    form.signature == signature
                    and (not self.config.content_words_only or form.is_content)
                    for form in self._word_forms[i]
                )
            )
        ]

        self._word_candidate_cache[key] = allowed

        if len(self._word_candidate_cache) > 64:
            self._word_candidate_cache.popitem(last=False)

        return allowed

    def _word_block_reason(self, leader):
        self._prepare_words()
        forms = self._word_forms[leader]

        if not forms:
            return "unknown_word"

        if self.config.content_words_only and not forms[0].is_content:
            return "not_content_word"

        if self.config.skip_word_prefixes and self._word_dictionary.has_longer_form(
            self.normalized_texts[leader]
        ):
            return "dictionary_prefix"

        return None

    def count_selected(self, token_ids, row=0):
        self.selected_candidates = sum(
            token_ids[step - 1] in ids
            for step, offer_row, ids in self._offers
            if offer_row == row and step <= len(token_ids)
        )

        return self.selected_candidates

    def summary(self):
        return {
            "config": asdict(self.config),
            "calls": self.calls,
            "rows_seen": self.rows_seen,
            "triggered": self.triggered,
            "modified": self.modified,
            "promoted_logits": self.promoted_logits,
            "selected_candidates": self.selected_candidates,
            "skipped": dict(self.skipped),
            "boundary_guards": self.boundary_guards,
            "boundary_trace": self.boundary_trace,
            "trace": self.trace,
        }

    @torch.no_grad()
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        if scores.ndim != 2 or scores.shape[1] < self.vocab_size:
            raise ValueError("scores должны иметь форму [batch, vocab] и покрывать словарь")

        if input_ids.shape[0] != scores.shape[0]:
            raise ValueError("Размер batch у input_ids и scores должен совпадать")

        self.calls += 1
        result = scores
        pending = self._pending_words
        self._pending_words = []

        for row in range(scores.shape[0]):
            self.rows_seen += 1
            fire = self._rng.random() < self.config.trigger_probability
            source = scores[row]

            if pending:
                prefix = input_ids[row].detach().cpu()
                selected = int(prefix[-1])

                guarded = any(
                    prefix.numel() == previous.numel() + 1
                    and selected in candidates
                    and torch.equal(prefix[:-1], previous)
                    for previous, candidates in pending
                )

                if guarded:
                    self._prepare(scores.device)
                    boundary = torch.zeros(scores.shape[1], dtype=torch.bool, device=scores.device)
                    boundary[: self.vocab_size] = self._device_boundary
                    guarded_source = source.masked_fill(~boundary, -torch.inf)

                    if not torch.isfinite(guarded_source).any():
                        raise ValueError(
                            "Невозможно закрыть подменённое слово: все разделители уже запрещены"
                        )

                    if result is scores:
                        result = scores.clone()

                    result[row] = guarded_source
                    self.boundary_guards += 1

                    if len(self.boundary_trace) < self.config.trace_limit:
                        self.boundary_trace.append(
                            {
                                "step": self.calls,
                                "row": row,
                                "word_id": selected,
                                "word": self.texts[selected],
                                "original_top": int(source.argmax().item()),
                                "boundary_top": int(guarded_source.argmax().item()),
                            }
                        )

                    source = guarded_source

            if not fire:
                self.skipped["coin_miss"] += 1
                continue

            self.triggered += 1
            leader = int(source.argmax().item())

            if leader >= self.vocab_size or not self.feature_ids[leader]:
                self.skipped["special_or_nonletter"] += 1
                continue

            if self._cpu_lengths[leader].item() < self.config.min_token_letters:
                self.skipped["too_short"] += 1
                continue

            if self.config.word_starts_only and not self.word_starts[leader]:
                self.skipped["not_word_start"] += 1
                continue

            word_candidates = None

            if self.config.whole_words_only:
                word_candidates = self._word_candidates(leader)

                if not word_candidates:
                    self.skipped[
                        self._word_block_reason(leader) or "no_grammatical_candidates"
                    ] += 1
                    continue

            self._prepare(scores.device)
            query = torch.zeros((self._device_features.shape[1], 1), device=scores.device)
            query[list(self.feature_ids[leader]), 0] = 1.0
            intersection = torch.sparse.mm(self._device_features, query).squeeze(1)
            union = self._device_sizes + len(self.feature_ids[leader]) - intersection
            similarity = intersection / union.clamp_min(1)

            valid = (
                (similarity > 0)
                & (similarity >= self.config.min_similarity)
                & torch.isfinite(source[: self.vocab_size])
            )

            valid[leader] = False
            valid &= self._device_lengths >= self.config.min_token_letters

            if self.config.word_starts_only:
                valid &= self._device_word_starts

            if self.config.exclude_surface_variants:
                valid &= self._device_surfaces != self._device_surfaces[leader]

            if word_candidates is not None:
                word_mask = torch.zeros(self.vocab_size, dtype=torch.bool, device=scores.device)
                word_mask[word_candidates] = True
                valid &= word_mask

            ranked = similarity.masked_fill(~valid, -torch.inf)
            values, candidates = ranked.topk(min(self.config.num_candidates, self.vocab_size))
            keep = torch.isfinite(values)
            candidates, values = candidates[keep], values[keep]

            if candidates.numel() == 0:
                self.skipped["no_similar_candidates"] += 1
                continue

            before = source[candidates].float()

            if self.config.mode == "add":
                delta = torch.full_like(values, self.config.strength)
            elif self.config.mode == "jaccard":
                delta = self.config.strength * values
            elif self.config.mode == "multiply":
                delta = torch.full_like(values, math.log(self.config.strength))
            else:
                delta = source[leader].float() + self.config.strength - before

            if result is scores:
                result = scores.clone()

            result[row, candidates] += delta.to(scores.dtype)
            result[row, leader] -= self.config.leader_penalty
            self.modified += 1
            self.promoted_logits += candidates.numel()
            self._offers.append((self.calls, row, frozenset(candidates.tolist())))

            if self.config.whole_words_only:
                self._pending_words.append(
                    (input_ids[row].detach().cpu().clone(), frozenset(candidates.tolist()))
                )

            if len(self.trace) < self.config.trace_limit:
                old_probs = source.float().softmax(dim=-1)
                new_probs = result[row].float().softmax(dim=-1)

                self.trace.append(
                    {
                        "step": self.calls,
                        "row": row,
                        "leader_id": leader,
                        "leader": self.texts[leader],
                        "leader_penalty": self.config.leader_penalty,
                        "leader_lemma": self._word_forms[leader][0].lemma
                        if self.config.whole_words_only
                        else None,
                        "leader_morphology": self._word_forms[leader][0].signature
                        if self.config.whole_words_only
                        else None,
                        "candidates": [
                            {
                                "id": token_id,
                                "text": self.texts[token_id],
                                "jaccard": jac,
                                "delta": change,
                                "logit_before": old,
                                "logit_after": new,
                                "prob_before": p_old,
                                "prob_after": p_new,
                            }
                            for token_id, jac, change, old, new, p_old, p_new in zip(
                                candidates.tolist(),
                                values.tolist(),
                                delta.tolist(),
                                before.tolist(),
                                result[row, candidates].float().tolist(),
                                old_probs[candidates].tolist(),
                                new_probs[candidates].tolist(),
                            )
                        ],
                    }
                )

        return result

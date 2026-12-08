from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
    LogitsProcessorList,
    set_seed,
)

from jaccard_processor import JaccardConfig, JaccardTwinsLogitsProcessor


MODEL_ID = "Qwen/Qwen3.5-9B"
DEFAULT_PROMPT = (
    "Объясни, из чего состоит атом и как устроено его ядро. "
    "Ответь одним абзацем из трёх предложений."
)


def load_model(model_id: str = MODEL_ID):
    if not torch.cuda.is_available():
        raise RuntimeError("Нужна CUDA-сборка PyTorch и NVIDIA GPU. См. README.md.")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    config = AutoConfig.from_pretrained(model_id)
    text_config = config.get_text_config(decoder=True)

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
        llm_int8_skip_modules=[],
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model, loading_info = AutoModelForCausalLM.from_pretrained(
        model_id,
        config=text_config,
        quantization_config=quantization,
        device_map={"": "cuda:0"},
        dtype=dtype,
        attn_implementation="sdpa",
        output_loading_info=True,
    )

    if loading_info.get("missing_keys") or loading_info.get("mismatched_keys"):
        raise RuntimeError(f"Веса текстовой модели загружены не полностью: {loading_info}")

    model.eval()

    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("Не все параметры модели находятся на CUDA")

    return tokenizer, model


def compare(
    tokenizer,
    model,
    processor,
    prompt=DEFAULT_PROMPT,
    max_new_tokens=128,
    seed=42,
    *,
    temperature=1.0,
    top_p=1.0,
    top_k=0,
    include_baseline=True,
):
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens должно быть >= 1")

    if hasattr(processor, "configure_generation"):
        processor.configure_generation(prompt, max_new_tokens)

    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    inputs = tokenizer(formatted, add_special_tokens=False, return_tensors="pt").to("cuda:0")

    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=1.0,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )

    results = {}

    for name, processors in (
        ("baseline", LogitsProcessorList()),
        ("jaccard", LogitsProcessorList([processor])),
    ):
        if name == "baseline" and not include_baseline:
            continue

        processor.reset()
        set_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()

        context = (
            processor.model_context(model)
            if name == "jaccard" and hasattr(processor, "model_context")
            else nullcontext()
        )

        with torch.inference_mode(), context:
            output = model.generate(
                **inputs,
                generation_config=generation_config,
                logits_processor=processors,
                logits_to_keep=1
            )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        generated = output[0, inputs.input_ids.shape[1] :]
        token_ids = generated.tolist()
        eos_ids = generation_config.eos_token_id
        eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
        finished_by_eos = bool(token_ids and token_ids[-1] in eos_ids)

        if name == "jaccard":
            processor.count_selected(token_ids)

            for event in (
                processor.trace if getattr(processor, "trace_kind", "tokens") == "tokens" else []
            ):
                chosen = token_ids[event["step"] - 1]
                event["chosen_id"] = chosen
                event["chosen_text"] = tokenizer.decode([chosen], skip_special_tokens=False)
                event["chosen_was_candidate"] = any(c["id"] == chosen for c in event["candidates"])

        results[name] = {
            "text": tokenizer.decode(generated, skip_special_tokens=True),
            "token_ids": token_ids,
            "tokens": int(generated.numel()),
            "finished_by_eos": finished_by_eos,
            "finish_reason": "eos" if finished_by_eos else "length",
            "seconds": round(elapsed, 3),
            "peak_cuda_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        }

    quantization = model.config.quantization_config

    return {
        "model": model.config._name_or_path,
        "model_class": type(model).__name__,
        "quantization": quantization.to_dict()
        if hasattr(quantization, "to_dict")
        else quantization,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "prompt": prompt,
        "formatted_prompt": formatted,
        "seed": seed,
        "generation_config": generation_config.to_dict(),
        "results": results,
        "processor": processor.summary(),
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processor", choices=["tokens", "anchors"], default="anchors")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)

    parser.add_argument("--trigger-probability", type=float)
    parser.add_argument("--num-candidates", type=int)
    parser.add_argument(
        "--mode", choices=["add", "jaccard", "multiply", "leader"], default="leader"
    )
    parser.add_argument("--strength", type=float)
    parser.add_argument("--min-similarity", type=float)

    parser.add_argument("--min-token-letters", type=int, default=4)
    parser.add_argument("--word-starts-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--exclude-surface-variants", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--whole-words-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--match-morphology", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--content-words-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-word-prefixes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--leader-penalty", type=float, default=0.0)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--trace-limit", type=int)

    parser.add_argument("--lookahead-tokens", type=int, default=8)
    parser.add_argument("--max-word-tokens", type=int, default=8)

    parser.add_argument("--cooldown-words", type=int, default=1)
    parser.add_argument("--max-per-sentence", type=int, default=2)
    parser.add_argument("--max-replacements", type=int, default=6)
    parser.add_argument("--min-importance", type=float, default=0.5)

    parser.add_argument("--candidate-min-frequency", type=float, default=3.0)
    parser.add_argument("--lexicon-size", type=int, default=40000)
    parser.add_argument(
        "--consistent-substitutions", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--protect-first-word", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--output", type=Path, default=Path("results/lab5.json"))

    args = parser.parse_args()

    defaults = (
        dict(
            trigger_probability=1.0,
            num_candidates=2,
            strength=0.8,
            min_similarity=0.45,
            max_new_tokens=400,
            temperature=0.65,
            top_p=0.9,
            top_k=40,
            trace_limit=400,
        )
        if args.processor == "anchors"
        else dict(
            trigger_probability=0.5,
            num_candidates=5,
            strength=1.0,
            min_similarity=0.2,
            max_new_tokens=192,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            trace_limit=192,
        )
    )

    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    common = dict(
        trigger_probability=args.trigger_probability,
        num_candidates=args.num_candidates,
        mode=args.mode,
        strength=args.strength,
        min_similarity=args.min_similarity,
        seed=args.seed,
        trace_limit=args.trace_limit,
    )

    if args.processor == "anchors":
        from anchor_processor import AnchorConfig, AnchorWordsLogitsProcessor

        config = AnchorConfig(
            **common,
            min_word_letters=args.min_token_letters,
            lookahead_tokens=args.lookahead_tokens,
            max_word_tokens=args.max_word_tokens,
            cooldown_words=args.cooldown_words,
            max_per_sentence=args.max_per_sentence,
            max_replacements=args.max_replacements,
            min_importance=args.min_importance,
            lexicon_size=args.lexicon_size,
            candidate_min_frequency=args.candidate_min_frequency,
            consistent_substitutions=args.consistent_substitutions,
            protect_first_word=args.protect_first_word,
        )
    else:
        config = JaccardConfig(
            **common,
            min_token_letters=args.min_token_letters,
            word_starts_only=args.word_starts_only,
            exclude_surface_variants=args.exclude_surface_variants,
            whole_words_only=args.whole_words_only,
            match_morphology=args.match_morphology,
            content_words_only=args.content_words_only,
            skip_word_prefixes=args.skip_word_prefixes,
            leader_penalty=args.leader_penalty,
        )

    print(f"Загрузка {MODEL_ID} на CUDA...", flush=True)
    tokenizer, model = load_model()
    print("Построение словаря и признаков...", flush=True)

    processor = (
        AnchorWordsLogitsProcessor(tokenizer, config)
        if args.processor == "anchors"
        else JaccardTwinsLogitsProcessor(tokenizer, config)
    )

    report = compare(
        tokenizer,
        model,
        processor,
        args.prompt,
        args.max_new_tokens,
        args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for name, result in report["results"].items():
        ending = "EOS" if result["finished_by_eos"] else "лимит длины"
        print(f"\n{name} ({result['tokens']} токенов, {result['seconds']} с, {ending}):\n{result['text']}")

    print(f"\nСрабатываний: {processor.triggered}, изменений: {processor.modified}.")
    print(f"Повышено логитов: {processor.promoted_logits}; выбран кандидат: {processor.selected_candidates} раз.")

    if args.processor == "anchors":
        for change in processor.replacements:
            print(f"  {change['from']} → {change['to']} (J={change['jaccard']:.3f})")


if __name__ == "__main__":
    main()

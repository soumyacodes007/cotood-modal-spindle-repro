import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"

AUTHOR_REPO = "maxliang114514/CoT-OOD"
AUTHOR_COMMIT = "813942379e366aa4b3136353daa642041ea9cd03"
RAW = f"https://raw.githubusercontent.com/{AUTHOR_REPO}/{AUTHOR_COMMIT}/atom-task"
AUTHOR_FILES = {
    "train_1step.jsonl": "datasets/train_1step.jsonl",
    "train_3step.jsonl": "datasets/train_3step.jsonl",
    "test_3step.jsonl": "datasets/test_3step.jsonl",
    "test_5step.jsonl": "datasets/test_5step.jsonl",
    "test_7step.jsonl": "datasets/test_7step.jsonl",
    "test_9step.jsonl": "datasets/test_9step.jsonl",
    "prompt_cot_atom.txt": "src/prompts/prompt_cot_atom.txt",
    "prompt_nocot_atom.txt": "experiments/table1_main_nocot/prompts/prompt_nocot_atom.txt",
    "gen_response_vllm.py": "src/gen_response_vllm.py",
}

BASE_MODEL = "Qwen/Qwen3-4B"
LORA_RANK = 16
EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
WARMUP_STEPS = 100
MAX_SEQ_LENGTH = 1024
MAX_NEW_TOKENS = 2048
TEST_STEPS = (3, 5, 7, 9)
TEST_SAMPLES = 500
SEEDS = (42, 2026, 12345)
_TOKENIZER = None
HOOKS = {"metric": None, "saved": None}


def emit(kind, *args):
    hook = HOOKS.get(kind)
    if hook:
        hook(*args)


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    return _TOKENIZER


@dataclass(frozen=True)
class Arm:
    name: str
    fmt: str
    train_file: str
    seed: int


ARMS = (
    [Arm(f"cot_3step_s{s}", "cot", "train_3step.jsonl", s) for s in SEEDS]
    + [Arm(f"nocot_3step_s{s}", "nocot", "train_3step.jsonl", s) for s in SEEDS]
    + [
        Arm("cot_1step_s42", "cot", "train_1step.jsonl", 42),
        Arm("nocot_1step_s42", "nocot", "train_1step.jsonl", 42),
    ]
)


def fetch_author_files() -> dict:
    DATA_DIR.mkdir(exist_ok=True)
    digests = {}
    for local, remote in AUTHOR_FILES.items():
        path = DATA_DIR / local
        if not path.exists():
            with urllib.request.urlopen(f"{RAW}/{remote}", timeout=120) as response:
                path.write_bytes(response.read())
        digests[local] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def load_jsonl(name: str) -> list:
    with open(DATA_DIR / name, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def released_eval_template() -> str:
    source = (DATA_DIR / "gen_response_vllm.py").read_text(encoding="utf-8")
    match = re.search(r'NOCOT_PROMPT_TEMPLATE = """(.*?)"""', source, re.S)
    if not match:
        raise RuntimeError("NOCOT_PROMPT_TEMPLATE not found in the author's gen_response_vllm.py")
    return match.group(1)


def fill(template: str, sample: dict, replace_input: bool) -> str:
    input_text = sample.get("input", "")
    chain = sample.get("task_chain_readable", sample.get("task_chain", ""))
    prompt = template.replace("{input_sequence}", input_text).replace("{task_chain}", chain)
    if replace_input:
        prompt = prompt.replace("{input}", input_text)
    return prompt


def cot_target(sample: dict) -> str:
    chain_text = sample.get("task_chain_readable", sample.get("task_chain", ""))
    if "→" in chain_text:
        chain = [t.strip() for t in chain_text.split("→")]
    elif "->" in chain_text:
        chain = [t.strip() for t in chain_text.split("->")]
    else:
        chain = [chain_text.strip()]
    lines = []
    for i, step in enumerate(sample.get("reasoning_steps", [])):
        lines.append(
            f"Step {i + 1}: Task_Chain: [{', '.join(chain[i:])}] "
            f"| Input_Sequence: [{step.get('input', '')}] "
            f"| → Output_Sequence: [{step.get('output', '')}] "
            f"| Task_Chain: [{', '.join(chain[i + 1:])}]"
        )
    return "\n".join(lines) + f"\nFinal Answer: [{sample.get('output', '')}]"


def training_text(sample: dict, fmt: str, templates: dict, tokenizer) -> str:
    if fmt == "cot":
        prompt = fill(templates["cot"], sample, replace_input=True)
        output = sample.get("output", "")
        if "Step" not in output:
            output = cot_target(sample)
    else:
        prompt = fill(templates["nocot"], sample, replace_input=False)
        output = f"Final Answer: [{sample.get('output', '')}]"
    messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": output}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )


def eval_prompt_tokens(sample: dict, template: str, tokenizer) -> list:
    prompt = fill(template, sample, replace_input=False)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer(text, add_special_tokens=True)["input_ids"]


def extract_final_answer(text):
    if text is None:
        return None
    text = re.sub(r"<BOS>|<EOS>|<\|endoftext\|>|</?s>|<\|eos\|>", "", text)
    text = text.strip()
    for marker in ("Final Answer:", "Answer:"):
        if marker in text:
            answer = text.split(marker)[-1].strip()
            if " Step" in answer:
                answer = answer.split(" Step")[0].strip()
            answer = answer.strip('"').strip("'").strip()
            if answer.startswith("[") and answer.endswith("]"):
                answer = answer[1:-1]
            return answer
    if "Output:" in text:
        parts = text.split("Output:")
        if len(parts) > 1:
            answer = parts[-1].strip()
            if " Step" in answer:
                answer = answer.split(" Step")[0].strip()
            answer = answer.strip('"').strip("'").strip()
            if answer.startswith("[") and answer.endswith("]"):
                answer = answer[1:-1]
            return answer
    return text.strip('"').strip("'").strip("[]").strip()


def lr_at(step: int, total_steps: int) -> float:
    if step < WARMUP_STEPS:
        return LEARNING_RATE * step / max(1, WARMUP_STEPS)
    return LEARNING_RATE * max(0.0, (total_steps - step) / max(1, total_steps - WARMUP_STEPS))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class Run:
    def __init__(self, run_dir: Path, args):
        self.dir = run_dir
        self.args = args
        self.state_path = run_dir / "state.json"
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {}

    def save(self):
        write_json(self.state_path, self.state)
        emit("saved", self.dir)

    def arm_state(self, arm: Arm) -> dict:
        return self.state.setdefault("arms", {}).setdefault(arm.name, {})


async def train_arm(service, arm: Arm, run: Run, templates: dict, max_steps: int | None):
    from tinker import types

    record = run.arm_state(arm)
    if record.get("sampler_path"):
        return record["sampler_path"]

    started = time.time()
    client = await service.create_lora_training_client_async(
        base_model=BASE_MODEL, rank=LORA_RANK, seed=arm.seed, train_unembed=False
    )
    tokenizer = get_tokenizer()
    samples = load_jsonl(arm.train_file)
    sequences = []
    truncated = 0
    for sample in samples:
        ids = tokenizer(
            training_text(sample, arm.fmt, templates, tokenizer),
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            add_special_tokens=True,
        )["input_ids"]
        truncated += len(ids) >= MAX_SEQ_LENGTH
        sequences.append(ids)

    rng = random.Random(arm.seed)
    batches = []
    for _ in range(EPOCHS):
        order = list(range(len(sequences)))
        rng.shuffle(order)
        batches += [order[i:i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]
    if max_steps:
        batches = batches[:max_steps]
    total_steps = EPOCHS * math.ceil(len(sequences) / BATCH_SIZE)

    curve = []
    train_tokens = 0
    pending = None

    async def collect(item):
        step, lr, tokens, fb, op = item
        output = await fb.result_async()
        await op.result_async()
        metrics = dict(output.metrics)
        curve.append({"step": step, "lr": lr, "target_tokens": tokens, **metrics})
        emit("metric", "train", arm.name, step, metrics)
        if step % 50 == 0:
            print(f"[{arm.name}] step {step}/{len(batches)} lr={lr:.2e} {metrics}", flush=True)

    for step, batch in enumerate(batches):
        targets = sum(len(sequences[i]) - 1 for i in batch)
        data = []
        for i in batch:
            ids = sequences[i]
            data.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(ids[:-1]),
                    loss_fn_inputs={
                        "target_tokens": ids[1:],
                        "weights": [1.0 / targets] * (len(ids) - 1),
                    },
                )
            )
        lr = lr_at(step, total_steps)
        fb = await client.forward_backward_async(data, "cross_entropy")
        op = await client.optim_step_async(
            types.AdamParams(
                learning_rate=lr, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0
            )
        )
        train_tokens += targets
        if pending:
            await collect(pending)
        pending = (step, lr, targets, fb, op)
    if pending:
        await collect(pending)

    saved = await (await client.save_weights_for_sampler_async(name=f"{run.dir.name}-{arm.name}")).result_async()
    record.update(
        {
            "sampler_path": saved.path,
            "train_examples": len(sequences),
            "truncated_examples": int(truncated),
            "optimizer_steps": len(batches),
            "scheduled_steps": total_steps,
            "train_target_tokens": train_tokens,
            "train_seconds": round(time.time() - started, 1),
        }
    )
    write_json(run.dir / "curves" / f"{arm.name}.json", curve)
    run.save()
    return saved.path


async def eval_arm(service, arm: Arm, run: Run, templates: dict, n_samples: int, gate):
    from tinker import types

    record = run.arm_state(arm)
    sampler = await service.create_sampling_client_async(model_path=record["sampler_path"])
    tokenizer = get_tokenizer()
    stop_ids = [tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    params = types.SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=0.0, top_p=1.0, stop=stop_ids)

    prompt_sets = {"released": templates["released_eval"]}
    if run.args.matched_eval and arm.fmt == "cot":
        prompt_sets["matched"] = templates["cot"]

    async def one(tokens):
        async with gate:
            response = await sampler.sample_async(
                prompt=types.ModelInput.from_ints(tokens), num_samples=1, sampling_params=params
            )
        sequence = response.sequences[0]
        return list(sequence.tokens), str(sequence.stop_reason)

    results = record.setdefault("eval", {})
    for prompt_set, template in prompt_sets.items():
        for steps in TEST_STEPS:
            key = f"{prompt_set}/{steps}step"
            if key in results:
                continue
            started = time.time()
            tests = load_jsonl(f"test_{steps}step.jsonl")[:n_samples]
            outputs = await asyncio.gather(*(one(eval_prompt_tokens(s, template, tokenizer)) for s in tests))
            rows, correct, generated = [], 0, 0
            for sample, (tokens, stop_reason) in zip(tests, outputs):
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                predicted = extract_final_answer(text)
                label = extract_final_answer(sample["output"])
                ok = predicted is not None and predicted.strip() == label.strip()
                correct += ok
                generated += len(tokens)
                rows.append({"predict": text, "label": label, "correct": ok, "stop_reason": stop_reason})
            pred_path = run.dir / "predictions" / arm.name / f"{prompt_set}_{steps}step.jsonl"
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            pred_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            results[key] = {
                "correct": correct,
                "total": len(tests),
                "accuracy": round(100 * correct / len(tests), 2),
                "generated_tokens": generated,
                "seconds": round(time.time() - started, 1),
            }
            print(f"[{arm.name}] {key}: {results[key]['accuracy']}%", flush=True)
            emit("metric", "eval", arm.name, steps, {prompt_set: results[key]["accuracy"]})
            run.save()


def summarize(run: Run, digests: dict) -> dict:
    arms = run.state.get("arms", {})

    def acc(name, key):
        return arms.get(name, {}).get("eval", {}).get(key, {}).get("accuracy")

    table = {}
    for fmt in ("cot", "nocot"):
        for prompt_set in ("released", "matched"):
            row = {}
            for steps in TEST_STEPS:
                values = [acc(f"{fmt}_3step_s{s}", f"{prompt_set}/{steps}step") for s in SEEDS]
                values = [v for v in values if v is not None]
                if values:
                    row[f"{steps}step"] = {
                        "mean": round(statistics.mean(values), 2),
                        "std": round(statistics.pstdev(values), 2) if len(values) > 1 else None,
                        "seeds": values,
                    }
            if row:
                table[f"{fmt}_3step/{prompt_set}"] = row

    paper = {
        "cot_3step": {"3step": 99.33, "5step": 95.73, "7step": 88.87, "9step": 79.27},
        "nocot_3step": {"3step": 75.87, "5step": 30.20, "7step": 11.00, "9step": 5.13},
        "cot_1step": {"3step": 91.80},
        "nocot_1step": {"3step": 10.93},
    }

    verdict = None
    cot = table.get("cot_3step/matched") or table.get("cot_3step/released", {})
    nocot = table.get("nocot_3step/released", {})
    if all(k in cot and k in nocot for k in ("7step", "9step")):
        gap7 = cot["7step"]["mean"] - nocot["7step"]["mean"]
        gap9 = cot["9step"]["mean"] - nocot["9step"]["mean"]
        falsified = gap7 < 20 or gap9 < 20
        verdict = {
            "gap_7step_points": round(gap7, 2),
            "gap_9step_points": round(gap9, 2),
            "falsification_rule": "falsified if the 3-step-trained CoT minus No-CoT gap at 7 or 9 steps is under 20 points, or CoT at 9 steps collapses to the No-CoT level",
            "compared": "CoT arms with their CoT training prompt vs No-CoT arms with the released No-CoT prompt" if table.get("cot_3step/matched") else "both with the released No-CoT prompt",
            "verdict": "falsified" if falsified else "verified",
        }

    single = {
        "cot_1step_3step": acc("cot_1step_s42", "matched/3step") or acc("cot_1step_s42", "released/3step"),
        "nocot_1step_3step": acc("nocot_1step_s42", "released/3step"),
    }

    return {
        "paper": "arXiv:2611.06438",
        "smoke_test": bool(run.args.smoke),
        "claim_card": "https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers",
        "author_code": f"https://github.com/{AUTHOR_REPO}/tree/{AUTHOR_COMMIT}",
        "author_files_sha256": digests,
        "setup": {
            "base_model": BASE_MODEL,
            "lora_rank": LORA_RANK,
            "lora_alpha": 32,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "warmup_steps": WARMUP_STEPS,
            "schedule": "linear",
            "max_seq_length": MAX_SEQ_LENGTH,
            "eval": f"greedy, max {MAX_NEW_TOKENS} new tokens, first {TEST_SAMPLES} items per test file",
            "runtime": "Modal Spindle multi-LoRA (Miles trainer, SGLang sampler)",
        },
        "paper_reported": paper,
        "three_step_training": table,
        "single_step_training": single,
        "claim_check": verdict,
        "arms": arms,
        "timing": run.state.get("timing", {}),
    }


async def main_async(args):
    import tinker

    service = tinker.ServiceClient(base_url=os.environ["TINKER_BASE_URL"], api_key=os.environ["TINKER_API_KEY"])
    return await reproduce(service, args)


async def reproduce(service, args):
    digests = fetch_author_files()
    templates = {
        "cot": (DATA_DIR / "prompt_cot_atom.txt").read_text(encoding="utf-8"),
        "nocot": (DATA_DIR / "prompt_nocot_atom.txt").read_text(encoding="utf-8"),
        "released_eval": released_eval_template(),
    }

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    run = Run(run_dir, args)
    run.state.setdefault("args", vars(args))
    run.save()

    if args.smoke:
        arms = [ARMS[0], ARMS[3]]
        max_steps, n_samples = 20, 20
    else:
        arms = [a for a in ARMS if not args.arms or a.name in args.arms]
        max_steps, n_samples = None, TEST_SAMPLES

    timing = run.state.setdefault("timing", {})
    timing.setdefault("started_unix", time.time())

    if not args.eval_only:
        t0 = time.time()
        await asyncio.gather(*(train_arm(service, a, run, templates, max_steps) for a in arms))
        timing["train_wall_seconds"] = round(timing.get("train_wall_seconds", 0) + time.time() - t0, 1)
        run.save()

    gate = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    await asyncio.gather(*(eval_arm(service, a, run, templates, n_samples, gate) for a in arms))
    timing["eval_wall_seconds"] = round(timing.get("eval_wall_seconds", 0) + time.time() - t0, 1)
    timing["finished_unix"] = time.time()
    run.save()

    summary = summarize(run, digests)
    write_json(run_dir / "results.json", summary)
    print(json.dumps({k: summary[k] for k in ("three_step_training", "single_step_training", "claim_check")}, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Reproduce CoT-OOD (arXiv:2611.06438) Table 1 on Modal Spindle")
    parser.add_argument("--run-name", default="full")
    parser.add_argument("--smoke", action="store_true", help="2 arms, 20 steps, 20 test items per length")
    parser.add_argument("--arms", nargs="*", help="subset of arm names")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--no-matched-eval", dest="matched_eval", action="store_false")
    parser.add_argument("--concurrency", type=int, default=128)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

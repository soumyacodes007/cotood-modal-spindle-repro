import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
CODE_IN_IMAGE = "/root/cotood"
RESULTS_VOLUME = "cotood-results"
UPLOAD_EVERY_S = 120


@dataclass
class CotOodProgram:
    model_name: str = "Qwen/Qwen3-4B"
    run_name: str = "full"
    smoke: bool = False
    hard_timeout_s: int = 7200
    concurrency: int = 128

    async def run(self, client: Any, ctx: Any) -> dict[str, Any]:
        try:
            async with asyncio.timeout(self.hard_timeout_s):
                return await self._run(client, ctx)
        except TimeoutError:
            raise RuntimeError(
                f"hard timeout: run exceeded {self.hard_timeout_s}s; stopped to cap GPU spend, partial results are in the {RESULTS_VOLUME} volume"
            ) from None

    async def _run(self, client: Any, ctx: Any) -> dict[str, Any]:
        import modal

        code = Path(CODE_IN_IMAGE)
        if not (code / "repro.py").is_file():
            raise RuntimeError(f"CoT-OOD code bundle missing at {code}")
        sys.path.insert(0, str(code))
        import repro

        run_dir = repro.RUNS_DIR / self.run_name
        volume = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)
        restored = await asyncio.to_thread(download_run, volume, self.run_name, run_dir)
        print(f"[cotood] restored {restored} files from {RESULTS_VOLUME}/{self.run_name}", flush=True)

        dirty = {"value": False}
        train_steps: dict[str, int] = {}

        def on_metric(kind: str, arm: str, step: int, metrics: dict) -> None:
            if kind == "train":
                loss = next((v for k, v in metrics.items() if "loss" in k), None)
                values = {f"train_loss/{arm}": loss} if loss is not None else {}
                train_steps[arm] = step
                if step % 25 == 0:
                    values["progress/min_arm_step"] = min(train_steps.values())
                if values:
                    ctx.log_metrics(step, **values)
            else:
                ctx.log_metrics(step, **{f"accuracy_{name}/{arm}": value for name, value in metrics.items()})

        def on_saved(_: Path) -> None:
            dirty["value"] = True

        repro.HOOKS["metric"] = on_metric
        repro.HOOKS["saved"] = on_saved

        async def uploader() -> None:
            while True:
                await asyncio.sleep(UPLOAD_EVERY_S)
                if dirty["value"]:
                    dirty["value"] = False
                    await asyncio.to_thread(upload_run, volume, self.run_name, run_dir)

        args = SimpleNamespace(
            run_name=self.run_name,
            smoke=self.smoke,
            arms=None,
            eval_only=False,
            matched_eval=True,
            concurrency=self.concurrency,
        )
        task = asyncio.create_task(uploader())
        started = time.time()
        try:
            summary = await repro.reproduce(client, args)
        finally:
            task.cancel()
            await asyncio.to_thread(upload_run, volume, self.run_name, run_dir)
        summary.setdefault("timing", {})["driver_wall_seconds"] = round(time.time() - started, 1)
        return {"claim_check": summary.get("claim_check"), "single_step_training": summary.get("single_step_training"), "three_step_training": summary.get("three_step_training"), "timing": summary["timing"]}


def upload_run(volume: Any, run_name: str, run_dir: Path) -> None:
    if not run_dir.is_dir():
        return
    with volume.batch_upload(force=True) as batch:
        batch.put_directory(str(run_dir), f"/{run_name}")


def download_run(volume: Any, run_name: str, run_dir: Path) -> int:
    try:
        entries = list(volume.iterdir(f"/{run_name}", recursive=True))
    except Exception as exc:
        if "not found" in str(exc).lower() or type(exc).__name__ == "NotFoundError":
            return 0
        raise
    count = 0
    for entry in entries:
        if getattr(entry, "type", None) is not None and "FILE" not in str(entry.type).upper():
            continue
        relative = Path(entry.path).relative_to(run_name) if not entry.path.startswith("/") else Path(entry.path.lstrip("/")).relative_to(run_name)
        target = run_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as handle:
            for chunk in volume.read_file(entry.path):
                handle.write(chunk)
        count += 1
    return count


def build_recipe(*, run_name: str, smoke: bool, hard_timeout_s: int) -> Any:
    from modal_dojo import SpindleRecipe

    ignore = ["runs", "runs/**", ".venv", ".venv/**", ".git", ".git/**", "**/__pycache__/**", "*.lock", "dojo_cotood.py"]

    def overlay(img: Any) -> Any:
        return img.pip_install("transformers>=4.51,<6", "jinja2>=3.1").add_local_dir(
            str(HERE), CODE_IN_IMAGE, copy=True, ignore=ignore
        )

    hf_token = os.environ.get("HF_TOKEN")
    import modal

    return SpindleRecipe(
        CotOodProgram(run_name=run_name, smoke=smoke, hard_timeout_s=hard_timeout_s),
        context_length=32768,
        trainer_gpu="H100",
        trainer_gpus_per_node=1,
        trainer_nodes=1,
        inference_gpu="H100",
        inference_gpus_per_node=1,
        detach=True,
        max_retries=0,
        cpu=4.0,
        memory=8192,
        image_overlay=overlay,
        secrets=[modal.Secret.from_dict({"HF_TOKEN": hf_token})] if hf_token else [],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CoT-OOD reproduction as a Modal Dojo + Spindle run")
    parser.add_argument("--run-name", default="full")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hard-timeout-s", type=int, default=7200)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    recipe = build_recipe(run_name=args.run_name, smoke=args.smoke, hard_timeout_s=args.hard_timeout_s)
    if not args.launch:
        print(json.dumps({"program": type(recipe.program).__name__, "run_name": args.run_name, "smoke": args.smoke, "hard_timeout_s": args.hard_timeout_s, "requirements": str(recipe.requirements)}, indent=2))
        return
    run = recipe.launch(show_output=True, yes=True)
    print(f"launched {run}")


if __name__ == "__main__":
    main()

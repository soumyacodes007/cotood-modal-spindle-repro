# CoT-OOD on Modal Spindle

Reproduction of the Table 1 claim in *Understanding the Out-of-Distribution Generalization of Chain-of-Thought Reasoning in LLMs* (arXiv:2611.06438), with every adapter trained and evaluated as one of eight LoRAs that share a single Qwen3-4B on [Modal Spindle](https://github.com/modal-projects/spindle).

## Claim

With Qwen3-4B LoRA-fine-tuned on 3-step Atom-Task chains, CoT-format training reaches 95.73 / 88.87 / 79.27 % on unseen 5-, 7- and 9-step chains, while No-CoT training reaches 30.20 / 11.00 / 5.13 %. With single-step training, CoT gets 91.80 % on 3-step chains against 10.93 % for No-CoT.

The claim is falsified if, with 3-step training, the CoT minus No-CoT gap on 7- or 9-step chains is under about 20 points, or CoT accuracy at 9 steps collapses to the No-CoT level.

## Arms

| Adapter | Format | Training data | Seed |
|---|---|---|---|
| `cot_3step_s{42,2026,12345}` | CoT | `train_3step` (1,667) | 3 seeds |
| `nocot_3step_s{42,2026,12345}` | No-CoT | `train_3step` (1,667) | 3 seeds |
| `cot_1step_s42` | CoT | `train_1step` (5,000) | 42 |
| `nocot_1step_s42` | No-CoT | `train_1step` (5,000) | 42 |

All eight train at the same time as separate LoRA clients on one trainer GPU, then sample from one SGLang replica.

## Settings kept from the author's code

Pinned to commit `813942379e366aa4b3136353daa642041ea9cd03`; `results.json` records the SHA-256 of every file used.

- Data, prompts, CoT target format and chat template (`enable_thinking=False`) as in `finetune_qwen_atom.py` and `finetune_qwen_atom_nocot.py`.
- LoRA rank 16, alpha 32, all seven linear projections.
- 3 epochs, 8 sequences per optimizer step, learning rate 5e-5, 100 warmup steps, linear decay, AdamW (0.9, 0.999, 1e-8), no weight decay, gradient clipping 1.0.
- Loss on every token of the chat text, prompt included, averaged over tokens, as `DataCollatorForLanguageModeling` does.
- Evaluation: greedy decoding, up to 2,048 new tokens, the first 500 items of each test file, and the author's `extract_final_answer` exact-match rule.
- Evaluation prompt: the released scripts do not pass `--prompt_file` at test time, so every model, CoT included, is evaluated with the No-CoT template in `gen_response_vllm.py`. That is the `released` set in `results.json`. CoT adapters are also evaluated with their training prompt, the `matched` set.

## Differences from the paper

- Training runs on Spindle's Miles/Megatron LoRA backend in bf16, not Hugging Face `Trainer` in fp16, and has no LoRA dropout (the paper uses 0.1).
- Sampling uses SGLang in bf16, not vLLM in fp16.
- Each seed sets both the LoRA initialization and the data order. In the released CoT script the seed is never passed to training, so the three CoT runs differ only through `PYTHONHASHSEED` and GPU nondeterminism.
- `finetune_qwen_atom.py` is described in its own header as a reconstruction of the original script.

## Result

Verdict: **verified**. Trained on 3-step problems, the CoT adapters keep most of their accuracy on longer 7- and 9-step problems, while the No-CoT adapters collapse. The gap is 76.7 points at 7 steps and 53.5 at 9 steps, against a falsification threshold of 20.

Accuracy (%) on the first 500 items of each test file. 3-step rows are the mean ± standard deviation of seeds 42, 2026 and 12345.

| Trained on 3-step | 3 steps | 5 steps | 7 steps | 9 steps |
|---|---|---|---|---|
| CoT, this run | 98.7 ± 0.1 | 93.4 ± 0.8 | 86.4 ± 1.6 | 56.5 ± 2.7 |
| CoT, paper | 99.3 | 95.7 | 88.9 | 79.3 |
| No-CoT, this run | 68.4 ± 1.3 | 27.0 ± 0.9 | 9.7 ± 0.6 | 3.0 ± 0.2 |
| No-CoT, paper | 75.9 | 30.2 | 11.0 | 5.1 |

| Trained on 1-step, tested on 3 steps (seed 42) | This run | Paper |
|---|---|---|
| CoT | 73.4 | 91.8 |
| No-CoT | 11.0 | 10.9 |

- The shape of the claim reproduces: CoT holds up as problems get longer, and No-CoT does not.
- At 3, 5 and 7 steps both arms land within about 3 points of the paper (No-CoT is 7.5 points lower at 3 steps).
- At 9 steps CoT reaches 56.5%, 23 points below the paper's 79.3%. The CoT 1-step arm is 18 points below the paper. The differences listed above (bf16, no LoRA dropout, SGLang) are candidate causes, untested here.
- CoT adapters are scored with the CoT prompt they were trained on. Scored with the released No-CoT prompt instead, they answer without reasoning and score under 8% at every length; those numbers are kept in `results.json` under `released`.

## Cost

Measured on Modal's billing report, for the smoke test and the full run together: about **$10**, of which about $6.80 is H100 time (about 1.7 H100-hours). The rest is CPU and memory on the trainer, sampler and driver containers.

That paid for 8 LoRA fine-tunes of Qwen3-4B (17.2M training tokens) and about 3.8M generated evaluation tokens across 48 test sets.

Why it is cheap:

- **One base model, eight adapters.** Spindle loads Qwen3-4B once on one H100 trainer and trains all 8 LoRAs in its adapter slots at the same time. Each arm does not need its own GPU or its own model load.
- **Packing more adapters made each step cheaper.** In the 2-adapter smoke test a training step took about 1 second, or 0.5 s per adapter. With 8 adapters a step took about 1.9 seconds, or 0.23 s per adapter: about twice as much training per GPU-second.
- **Training and evaluation share the deployment.** The sampler serves every adapter from the same base weights, so evaluating 8 adapters needs no extra model servers, and it scales to zero when idle.
- **Total wall time** was about 54 minutes after startup: 42 minutes of training (the six 3-step arms finished at 627 steps and the two 1-step arms at 1,875) and 12 minutes of evaluation.

## Run

The experiment runs as a Modal Dojo run, so its loss and accuracy charts appear in the Dojo dashboard. It needs a Modal account with Modal Dojo installed.

```bash
python dojo_cotood.py --smoke --run-name smoke --hard-timeout-s 1800 --launch   # 2 adapters, 20 steps, 20 test items
python dojo_cotood.py --run-name full --hard-timeout-s 7200 --launch            # all 8 adapters, full evaluation
modal volume get cotood-results /full runs/                                      # download the results
```

Results are saved to the `cotood-results` Modal volume every 2 minutes. A relaunch with the same run name resumes from them. The hard timeout stops the run, and its GPU spend, at the given limit.

`repro.py` also runs against any Spindle server directly: set `TINKER_BASE_URL` and `TINKER_API_KEY`, then use `./run.sh smoke|full|eval`.

## Outputs

- `runs/full/results.json`: accuracy by test length for every adapter, mean and standard deviation over seeds, the paper's numbers, the claim check, token counts and wall times.
- `runs/full/curves/`: training loss per step.
- `runs/full/predictions/`: every generation with its label and score.

## Takeaway

To be written by the participant.

# MobiQwen

**Post-training a 0.5B open-weight LLM for mobility: tool-call planning with SFT, next-place prediction with GRPO.**

A hands-on study, on a free Colab T4 GPU, of what supervised fine-tuning (SFT with LoRA) and reinforcement learning
(GRPO with designed rewards) can and cannot do with a very small model, `Qwen/Qwen2.5-0.5B-Instruct`, on two
mobility tasks. Every result comes with its evaluation code and is compared with a simple baseline.

<p align="center"><img src="assets/next_poi_acc5.png" width="760" alt="Acc@5 for next-place prediction: GRPO without history 40.5%, SFT with history 40.5%, SFT with history plus GRPO 47.5%, baseline 44.6%"></p>

## Highlights

- **Tool-call planning (MobilityBench).** From 0% to **96% exact tool sequences** and **85% exact arguments**,
  with valid JSON 99% of the time, after LoRA fine-tuning. One model handles two tasks (tool plans and place
  extraction, 96% exact) and almost never invents a place (1 case in 200 requests).
- **Next-place prediction (FourSquare NYC).** A GRPO **ranking reward** (1, 1/2, ... 1/5 depending on where the
  right place appears in a top-5 list) on top of a history-aware SFT adapter reaches **47.5% Acc@5** and
  **0.322 MRR@5**, and fixes the output format (76.5% → 100% valid lists).
- **Honest baselines.** A "user's most visited places" rule beats the LLM trained without history
  (44.6% vs 37.9% Acc@5 on all test users). That finding drove the next experiment: giving the model the user's history.
- **Reward design lessons.** An exact-match reward gives GRPO almost no signal on a 4,982-class problem.
  A graded ranking reward does. And a look inside one GRPO step shows the failure mode to watch:
  when a group's answers are identical, every advantage is zero and nothing is learned.

## Notebooks

| # | Notebook | What it shows | Status |
|---|---|---|---|
| 01 | [Tool planning with SFT](notebooks/01_tool_planning_sft.ipynb) | Intent + tool names → + arguments → multi-task with place extraction | ✅ run |
| 02 | [Next place: SFT vs GRPO](notebooks/02_next_poi_sft_vs_grpo.ipynb) | SFT, GRPO with exact and ranking rewards, full-test evaluation, baseline | ✅ run |
| 03 | [History-aware SFT + GRPO](notebooks/03_history_sft_grpo.ipynb) | History in the prompt, GRPO on top of the SFT adapter, error analysis | ✅ run |
| 04 | [Time-aware history (WIP)](notebooks/04_time_aware_history_wip.ipynb) | Time habits in the prompt, and inside one GRPO step (state, actions, advantages) | 🚧 partly run |

Each notebook is standalone, keeps the outputs of the original runs, and opens in Colab from its badge.

## Results

### Tool-call planning (MobilityBench, 100 held-out requests)

| Model | Valid JSON | Intent | Exact tool sequence | Exact arguments |
|---|---|---|---|---|
| Base model | 72–100% | 0–72% | 0–23% | 0% |
| SFT: intent + tools | 100% | 100% | 88% | – |
| SFT: + arguments | 100% | 99% | 94% | 76% |
| **SFT: multi-task (plans + places)** | **99%** | **99%** | **96%** | **85%** |

The base model's range depends on the prompt (with or without arguments). Place extraction in the multi-task model:
96% exact, start 26/26, via 10/10, end 141/146 found.

### Next-place prediction (FourSquare NYC, 4,982 possible places)

| Model | Test users | Acc@1 | Acc@5 | MRR@5 |
|---|---|---|---|---|
| Base model | 200 | 5.5% | – | – |
| SFT (LoRA) | 200 | 23.5% | – | – |
| GRPO, exact-place reward (from base) | 200 | 15.5% | – | – |
| GRPO, ranking reward (from base) | 1,429 | 15.1% | 37.9% | 0.237 |
| SFT with history | 200 | 22.0% | 40.5% | 0.288 |
| **SFT with history + GRPO, ranking reward** | 200 | **23.0%** | **47.5%** | **0.322** |
| Baseline: user's most visited places | 1,429 | 22.5% | 44.6% | – |

> **Caveat.** The baseline was measured on all 1,429 test users, the history models on a 200-user subset.
> Notebook 03 includes a cell that computes the baseline on the same 200 users; its result is not filled in yet.
> The error analysis also shows the model mostly re-ranks the user's history, so the fair comparison matters.

## Method in brief

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct`, LoRA (r = 16, alpha = 32, all linear layers), fp16 on a T4.
- **SFT:** TRL `SFTTrainer` on chat-formatted examples (system instruction, user request, assistant answer), 1 epoch.
- **GRPO:** TRL `GRPOTrainer`, 8 sampled answers per prompt, temperature 1.0, learning rate 1e-5, 150–200 steps.
  Rewards are plain Python functions:
  - **ranking reward:** 1 / rank of the right place in the top-5 list, 0 if absent;
  - **format reward:** +0.2 for exactly 5 distinct places (+0.1 in the exact-place variant).
- **No leakage:** test requests are split before building tasks. A training example never sees its own target in its history line.
  Time-aware history only uses visits before the predicted moment.
- **Evaluation:** greedy decoding, JSON parsing for plans, Acc@1, Acc@5 and MRR@5 for places.

More detail on the reward design and the GRPO failure mode: [docs/reward_design.md](docs/reward_design.md).

## Run it

**Colab (recommended).** Open a notebook from its badge, choose *Runtime → Change runtime type → T4 GPU*, run the
install cell, restart the session, then run the cells in order. Set `SAVE_DIR` to a Google Drive folder to keep
adapters if Colab disconnects.

**Locally (CUDA GPU).**
```bash
git clone https://github.com/youcefker/mobiqwen.git
cd mobiqwen
pip install -r requirements.txt
jupyter lab notebooks/
```

Datasets are downloaded from the Hugging Face Hub when the notebooks run. They are not redistributed in this repository.

## Roadmap

- [ ] Fill in the same-users baseline (notebook 03) and report it next to the models
- [ ] Run GRPO with the time-aware history prompt (notebook 04)
- [ ] Track policy entropy and the share of zero-advantage groups during GRPO
- [ ] Try `Qwen2.5-1.5B-Instruct` and more training data
- [ ] Add per-intent results and training curves
- [ ] Publish the adapters on the Hugging Face Hub

## Data and acknowledgements

- [MobilityBench](https://huggingface.co/datasets/GD-ML/MobilityBench) (GD-ML) for route-planning requests and tool calls.
- [FourSquare NYC POI](https://huggingface.co/datasets/w11wo/FourSquare-NYC-POI) (w11wo) for check-in trajectories.
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [TRL](https://github.com/huggingface/trl) and [PEFT](https://github.com/huggingface/peft).

Please check each dataset's licence on its Hugging Face page before reusing the data.

## Author

**Abdelfatah Kermali, PhD**, AI engineer (reinforcement learning, LLM post-training, mobility).
[LinkedIn](https://www.linkedin.com/in/kermali-abdelfatah-959661179) · abdelfatah.kermali@gmail.com

Code released under the [MIT licence](LICENSE).

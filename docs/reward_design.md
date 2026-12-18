# Reward design for GRPO: what worked, what did not, and why

## How GRPO learns

For each prompt, GRPO samples a **group** of G answers (G = 8 in training here), scores each one with the reward
functions, and computes each answer's **advantage** relative to its group:

```
advantage_i = (reward_i - mean(group rewards)) / (std(group rewards) + eps)
```

Answers better than their group's average are made more likely, worse ones less likely. There is no value network
(critic): the group itself is the baseline. That makes GRPO light enough for a free T4 GPU, but it has a direct
consequence: **if all answers in a group get the same reward, every advantage is zero and the prompt contributes no learning signal.**

## Experiment 1: exact-place reward (notebook 02)

```python
def correct_poi_reward(completions, answer, **kwargs):
    return [1.0 if poi_id(c[0]["content"]) == a else 0.0 for c, a in zip(completions, answer)]
```

With 4,982 possible places, a group of 8 answers will often contain **no** correct answer: all rewards are then 0 (plus the format bonus),
the group has no spread, and the advantage is zero. GRPO from the base model learned the **format**
(41.5% → 100%) but reached only 15.5% Acc@1, while SFT on the same data reached 23.5%.

## Experiment 2: ranking reward (notebooks 02 and 03)

The model lists 5 places and the reward gives partial credit:

```python
def rank_reward(completions, answer, **kwargs):
    rewards = []
    for c, a in zip(completions, answer):
        ids = poi_ids(c[0]["content"])[:5]
        rewards.append(1 / (ids.index(a) + 1) if a in ids else 0.0)   # 1, 1/2, 1/3, 1/4, 1/5 or 0
    return rewards

def list_format_reward(completions, **kwargs):
    return [0.2 if len(poi_ids(c[0]["content"])) == 5 else 0.0 for c in completions]
```

A graded reward spreads the scores within a group (one answer has the right place 2nd, another 4th, another not at all),
so advantages are non-zero more often. The format reward is small (0.2) so the model cannot win by formatting alone.
`poi_ids` removes duplicates, so repeating the same place five times does not earn the format bonus.

On top of the history-aware SFT adapter, this reward raised Acc@5 from 40.5% to **47.5%**, MRR@5 from 0.288 to
**0.322**, and valid lists from 76.5% to **100%** (200 test users).

## What one GRPO step looks like from the inside (notebook 04)

The last notebook samples G = 4 answers for one prompt with the trained model and prints, for each answer,
the log-probability of every token (each token is an **action** of the policy), the reward and the advantage.

In that run, every token had log-probability **0.00**: the policy had become **deterministic** on this prompt.
The 4 answers were identical, all got reward 0.20 (format only), and all advantages were **0.00**.

This is the failure mode to monitor in GRPO, beyond the reward itself: **low diversity within a group means no learning.**

Ways to keep a signal:
- a **graded** reward rather than a binary one (experiment 2);
- a higher sampling **temperature** or more **generations per prompt**;
- tracking **policy entropy** and the **share of zero-advantage groups** during training;
- filtering or re-weighting prompts that are always solved or never solved (no spread either way);
- a small KL or entropy term if the policy collapses too early.

## Checks against reward hacking

- The format reward is capped and smaller than any correct ranking reward.
- Duplicated places do not count towards the five.
- Evaluation uses greedy decoding on held-out users, separately from the training reward.
- Error analysis looks at real hits and misses (notebook 03), not only at the averaged reward.

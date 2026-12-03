"""M13 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

Exercises 1 and 2 are the reward: read the model's answer, and score it 1 or 0 by checking it.
3 turns a group of rewards into advantages: which answers beat their group. 4 measures how far
the model has moved from where it started, 5 is the GRPO loss that trains it, and 6 is pass@k,
which asks whether the model could already solve a problem if it tried several times.
train.py uses all six, plus your M11 bootstrap and MMLU exercises.

Check your work any time with:  make check M=13
Stuck?  make hint M=13 EX=1  (a nudge, logged on your dashboard)
"""

import math  # noqa: F401  (exercises 3 and 6 use it)
import re

try:
    import mlx.core as mx  # exercises 4 and 5 use it
except ImportError:  # MLX runs only on Apple-silicon Macs; exercises 1, 2, 3 and 6 work anywhere
    mx = None

ANSWER = re.compile(r"Answer:\s*\$?(-?\d[\d,]*)")  # "Answer:", maybe "$", then the number


# --- your exercises ---


def extract_answer(text):
    """Exercise 1. The number on the model's last "Answer:" line, as an int, or None.

    In plain words: find every "Answer: <number>" in the text (the ANSWER pattern above does
    this, and allows a "$" and commas like 1,234). Take the last one: a model that corrects
    itself means its final answer. Remove the commas and turn it into an int. No match: None.
    See lesson section 1.
    """
    # 1. found = ANSWER.findall(text)
    # 2. If not found: return None
    # 3. Return int(found[-1].replace(",", ""))
    raise NotImplementedError("Exercise 1: extract_answer")


def reward(text, answer, stopped):
    """Exercise 2. The reward for one reply: 1.0 if it is right, else 0.0.

    In plain words: a reply is right only if it stopped by itself (stopped is True; a reply cut
    off at the token limit never finished) and its extracted answer equals the true answer.
    Nothing in between: this reward is checked by code, not judged. See lesson section 1.
    """
    # 1. If stopped and extract_answer(text) == answer: return 1.0
    # 2. Return 0.0
    raise NotImplementedError("Exercise 2: reward")


def group_advantages(rewards, group_size, eps=1e-4):
    """Exercise 3. How much better each answer did than the others for the same problem.

    In plain words: rewards holds group_size answers for the first problem, then group_size for
    the next, and so on. For each group, subtract the group's mean reward and divide by the
    group's standard deviation (plus eps, so an all-equal group divides by eps, not 0). Above
    average gives a positive advantage, below average a negative one. Return one number per
    reward, in the same order. See lesson section 3.
    """
    # 1. out = []
    # 2. For start in range(0, len(rewards), group_size): g = rewards[start : start + group_size]
    # 3.     mean = sum(g) / len(g)
    # 4.     std = math.sqrt(sum((r - mean) ** 2 for r in g) / len(g))
    # 5.     out += [(r - mean) / (std + eps) for r in g]
    # 6. Return out
    raise NotImplementedError("Exercise 3: group_advantages")


def kl_estimate(logp, ref_logp):
    """Exercise 4. How far the model has moved from the reference, at each token.

    In plain words: logp and ref_logp are the log-probabilities the model being trained and the
    frozen starting model give each token. With d = ref_logp - logp, the estimate is
    exp(d) - d - 1: 0 when they agree, positive otherwise, never negative. See lesson section 5.
    """
    # 1. d = ref_logp - logp
    # 2. Return mx.exp(d) - d - 1
    raise NotImplementedError("Exercise 4: kl_estimate")


def grpo_loss(logp, old_logp, ref_logp, advantages, mask, beta, clip_eps=0.2):
    """Exercise 5. The GRPO loss, plus two numbers to watch: the mean KL and how much was clipped.

    In plain words: everything but advantages (one per answer) has one number per token.
    ratio = exp(logp - old_logp) says how much more likely the model now finds each token than
    when it wrote the answer. Each token's loss is minus the smaller of ratio * advantage and
    clip(ratio, 1 - clip_eps, 1 + clip_eps) * advantage, plus beta times kl_estimate. Average
    over each answer's own tokens (where mask is 1), then over the answers. The mean KL is
    averaged the same way. The clip fraction is the share of masked tokens whose ratio was
    clipped in the direction that matters: below 1 - clip_eps with a negative advantage, or
    above 1 + clip_eps with a positive one. Wrap both extras in mx.stop_gradient: they are for
    reading. See lesson section 5.
    """
    # 1. ratio = mx.exp(logp - old_logp); clipped = mx.clip(ratio, 1 - clip_eps, 1 + clip_eps)
    # 2. adv = advantages[:, None]   (one column, so it multiplies every token of its answer)
    # 3. kl = kl_estimate(logp, ref_logp)
    # 4. per_token = -mx.minimum(ratio * adv, clipped * adv) + beta * kl
    # 5. def per_answer(x): return (x * mask).sum(axis=1) / mask.sum(axis=1)
    # 6. loss = per_answer(per_token).mean(); mean_kl = per_answer(kl).mean()
    # 7. low = (ratio < 1 - clip_eps) & (adv < 0); high = (ratio > 1 + clip_eps) & (adv > 0)
    # 8. clip_fraction = ((low | high) * mask).sum() / mask.sum()
    # 9. Return loss, mx.stop_gradient(mean_kl), mx.stop_gradient(clip_fraction)
    raise NotImplementedError("Exercise 5: grpo_loss")


def pass_at_k(n, c, k):
    """Exercise 6. The chance that at least one of k tries is right, from n tries with c right.

    In plain words: if you picked k of the n answers at random, how likely is it that not all
    of them are wrong? That is 1 - C(n - c, k) / C(n, k), where C is math.comb ("n choose k").
    If there are fewer than k wrong answers (n - c < k), any k you pick include a right one:
    return 1.0. See lesson section 8.
    """
    # 1. If n - c < k: return 1.0
    # 2. Return 1 - math.comb(n - c, k) / math.comb(n, k)
    raise NotImplementedError("Exercise 6: pass_at_k")

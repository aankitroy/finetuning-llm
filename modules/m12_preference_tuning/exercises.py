"""M12 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

Exercise 1 measures how likely a model finds a whole reply. 2 and 3 turn your M10 model's own
rewrites into preference pairs: a score checked by code, then the best and the worst rewrite of
each prompt. 4 is the DPO loss, 5 says whether the model now prefers the better rewrite, and 6
is ORPO, a loss that needs no reference model. train.py uses all six, plus your M7
load_mlx_adapter and M10 assistant_mask.

Check your work any time with:  make check M=12
Stuck?  make hint M=12 EX=1  (a nudge, logged on your dashboard)
"""

try:
    import mlx.core as mx  # exercises 1, 4 and 6 use it
except ImportError:  # MLX runs only on Apple-silicon Macs; exercises 2, 3 and 5 work anywhere
    mx = None

BUZZ_PENALTY = 10  # points off for each buzzword still in the rewrite
REMOVED_PENALTY = 10  # points off when the Removed line isn't exactly the user's buzzwords
UNUSABLE = -100.0  # the score of a reply that isn't in the format, or never stopped


# --- given: the same helpers as M5 (chrf) and M10 (words, found_buzzwords, parse_reply) ---


def chrf(hypothesis, reference, max_n=6, beta=2.0):
    """chrF from M5 (given): 0 to 100, how many character n-grams two texts share."""
    hyp = hypothesis.replace(" ", "")
    ref = reference.replace(" ", "")
    precisions, recalls = [], []
    for n in range(1, max_n + 1):
        hyp_counts, ref_counts = {}, {}
        for i in range(len(hyp) - n + 1):
            gram = hyp[i : i + n]
            hyp_counts[gram] = hyp_counts.get(gram, 0) + 1
        for i in range(len(ref) - n + 1):
            gram = ref[i : i + n]
            ref_counts[gram] = ref_counts.get(gram, 0) + 1
        if len(hyp_counts) == 0 or len(ref_counts) == 0:
            continue
        matches = sum(min(c, ref_counts.get(g, 0)) for g, c in hyp_counts.items())
        precisions.append(matches / sum(hyp_counts.values()))
        recalls.append(matches / sum(ref_counts.values()))
    if len(precisions) == 0:
        return 0.0
    p = sum(precisions) / len(precisions)
    r = sum(recalls) / len(recalls)
    if p + r == 0:
        return 0.0
    return 100 * (1 + beta**2) * p * r / (beta**2 * p + r)


def words(text):
    """Lowercase words, letters only (given): 'Circle-back, ASAP!' gives circle, back, asap."""
    return "".join(c if c.isalpha() else " " for c in text.lower()).split()


def found_buzzwords(text, buzzwords):
    """The buzzwords in text, lowercased, each once, in the order they first appear (given)."""
    w = words(text)
    hits = []
    for i in range(len(w)):
        for b in buzzwords:
            phrase = words(b)
            if phrase and w[i : i + len(phrase)] == phrase and b.lower() not in hits:
                hits.append(b.lower())
    return hits


def parse_reply(text):
    """M10's two-line reply as {"plain", "removed": [...]}, or None if it isn't one (given)."""
    lines = text.strip().split("\n")
    if len(lines) != 2:
        return None
    if not lines[0].startswith("Plain: ") or not lines[1].startswith("Removed: "):
        return None
    plain = lines[0][len("Plain: ") :].strip()
    removed = lines[1][len("Removed: ") :].strip()
    if not plain or not removed:
        return None
    if removed.lower() == "none":
        return {"plain": plain, "removed": []}
    return {"plain": plain, "removed": [r.strip().lower() for r in removed.split(",") if r.strip()]}


# --- your exercises ---


def sequence_logprob(logits, targets, mask):
    """Exercise 1. How likely the model finds each reply: one number per row.

    In plain words: logits has shape (rows, positions, vocabulary). At each position, turn the
    logits into log-probabilities (log_softmax), take the one of the target token, and add them
    up over the positions where mask is 1 (the reply's tokens). The prompt doesn't count: the
    model didn't write it. See lesson section 4.
    """
    # 1. logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    # 2. picked = mx.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
    # 3. Return (picked * mask).sum(axis=-1)
    raise NotImplementedError("Exercise 1: sequence_logprob")


def score_reply(reply, reference, user_text, buzzwords):
    """Exercise 2. A score for one rewrite, checked by code: higher is better.

    In plain words: a reply that never stopped, or isn't in the two-line format, gets UNUSABLE.
    Otherwise start from chrF between its Plain line and the reference rewrite, take off
    BUZZ_PENALTY for each buzzword still in the Plain line, and take off REMOVED_PENALTY if the
    Removed words (in any order) aren't exactly the buzzwords found in the user's text.
    `reply` is {"text": ..., "stopped": True or False}. See lesson section 3.
    """
    # 1. parsed = parse_reply(reply["text"]); if not reply["stopped"] or parsed is None:
    #        return UNUSABLE
    # 2. score = chrf(parsed["plain"], reference)
    # 3. score -= BUZZ_PENALTY * len(found_buzzwords(parsed["plain"], buzzwords))
    # 4. If set(parsed["removed"]) != set(found_buzzwords(user_text, buzzwords)):
    #        score -= REMOVED_PENALTY
    # 5. Return score
    raise NotImplementedError("Exercise 2: score_reply")


def make_pairs(samples, scores, min_gap):
    """Exercise 3. One (chosen, rejected) pair per prompt: its best and its worst rewrite.

    In plain words: samples[prompt] is a list of rewrites and scores[prompt] their scores, in
    the same order. For each prompt, find the best and the worst. Skip the prompt if they are
    the same text, or if the best beats the worst by less than min_gap: a near-tie teaches the
    model nothing. See lesson section 3.
    """
    # 1. pairs = []
    # 2. For each prompt in samples: texts, s = samples[prompt], scores[prompt]
    # 3.     best = max(range(len(s)), key=lambda i: s[i]); worst = the same with min
    # 4.     If texts[best] == texts[worst] or s[best] - s[worst] < min_gap: continue
    # 5.     Append {"prompt": prompt, "chosen": texts[best], "rejected": texts[worst],
    #                "chosen_score": s[best], "rejected_score": s[worst]}
    # 6. Return pairs
    raise NotImplementedError("Exercise 3: make_pairs")


def dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta):
    """Exercise 4. The DPO loss, and the "rewards" it implies.

    In plain words: each argument holds one log-probability per pair (exercise 1): the model
    being trained (pol_) and the frozen starting model (ref_), for the chosen and the rejected
    reply. How far the model has moved toward the chosen reply, minus how far toward the
    rejected one, times beta, is the margin. The loss is -log(sigmoid(margin)), averaged: low
    when the margin is large. Write -log(sigmoid(x)) as mx.logaddexp(0, -x), which stays finite
    for any x. The rewards are beta * (pol - ref) for each reply, for reading only: wrap them in
    mx.stop_gradient. See lesson section 5.
    """
    # 1. chosen_move = pol_chosen - ref_chosen; rejected_move = pol_rejected - ref_rejected
    # 2. margin = beta * (chosen_move - rejected_move)
    # 3. loss = mx.logaddexp(0, -margin).mean()
    # 4. chosen_reward = mx.stop_gradient(beta * chosen_move); the same for rejected
    # 5. Return loss, chosen_reward, rejected_reward
    raise NotImplementedError("Exercise 4: dpo_loss")


def preference_accuracy(chosen_logps, rejected_logps, chosen_lens, rejected_lens):
    """Exercise 5. How often the model prefers the better rewrite.

    In plain words: for each pair, divide each reply's log-probability by its number of tokens
    (so a short reply doesn't win just for being short), and count the pairs where the chosen
    one is higher. Ties count as wrong. Return the share, from 0 to 1. See lesson section 7.
    """
    # 1. right = 0
    # 2. For c, r, nc, nr in zip(chosen_logps, rejected_logps, chosen_lens, rejected_lens):
    # 3.     If c / nc > r / nr: right += 1
    # 4. Return right / len(chosen_logps)
    raise NotImplementedError("Exercise 5: preference_accuracy")


def orpo_loss(logp_chosen, logp_rejected, len_chosen, len_rejected, lam):
    """Exercise 6. ORPO: learn the chosen reply and prefer it, with no reference model.

    In plain words: work per token: lc = logp_chosen / len_chosen, the same for lr. The first
    part is the usual training loss on the chosen reply: -lc, averaged. The second compares the
    odds of each reply, p / (1 - p); in log form log_odds = lp - log(1 - exp(lp)), and
    mx.log1p(-mx.exp(lp)) computes log(1 - exp(lp)) accurately. Subtract lam times the average
    log(sigmoid(log_odds of chosen - log_odds of rejected)). See lesson section 9.
    """
    # 1. lc = logp_chosen / len_chosen; lr = logp_rejected / len_rejected
    # 2. odds_c = lc - mx.log1p(-mx.exp(lc)); odds_r = the same with lr
    # 3. ratio = -mx.logaddexp(0, -(odds_c - odds_r))   (this is log(sigmoid(...)))
    # 4. Return (-lc).mean() - lam * ratio.mean()
    raise NotImplementedError("Exercise 6: orpo_loss")

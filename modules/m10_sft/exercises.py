"""M10 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

Exercises 1 and 2 turn your M9 pairs into chats in the assistant's reply format. Exercise 3 picks
which tokens the model learns from, 4 packs chats together to save padding, and 5 and 6 check, with
code, whether a reply is in the format. train.py uses all six, and your M7 load_mlx_adapter.

The helpers marked (given) are done for you: use them, don't change them.

Check your work any time with:  make check M=10
Stuck?  make hint M=10 EX=1  (a nudge, logged on your dashboard)
"""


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


def format_reply(pair, buzzwords):
    """Exercise 1. The assistant's reply for one pair, in the two-line format.

    In plain words: the first line is "Plain: " and the rewrite. The second is "Removed: " and
    the buzzwords found in the jargon side, joined with ", ", or "none" if there are none. A
    newline ("\\n") goes between the two lines, and nothing after the second. See lesson
    section 2.
    """
    # 1. removed = found_buzzwords(pair["jargon"], buzzwords)
    # 2. The second line's text: ", ".join(removed) if there are any, otherwise "none"
    # 3. Return f"Plain: {pair['plain']}\nRemoved: {...}"
    raise NotImplementedError("Exercise 1: format_reply")


def build_chat(pairs, system, buzzwords):
    """Exercise 2. One chat: a system turn, then a user and an assistant turn for each pair.

    In plain words: a chat is {"messages": [...]}, each message {"role": ..., "content": ...}.
    It starts with the system prompt. Then for every pair, in order, the user says the jargon
    and the assistant answers with format_reply. One pair gives a single exchange; three pairs
    give a conversation of three. See lesson section 3.
    """
    # 1. messages = [{"role": "system", "content": system}]
    # 2. For each pair: append {"role": "user", "content": pair["jargon"]},
    #    then {"role": "assistant", "content": format_reply(pair, buzzwords)}
    # 3. Return {"messages": messages}
    raise NotImplementedError("Exercise 2: build_chat")


def assistant_mask(ids, start_ids, end_id):
    """Exercise 3. The labels for one tokenized chat: learn from the assistant's replies only.

    In plain words: walk through the token ids. Every assistant reply starts right after
    start_ids (the tokens of "<|im_start|>assistant\\n") and ends with end_id (<|im_end|>).
    Inside a reply, the label is the token itself, and the end token gets its label too: that's
    how the model learns to stop. Everywhere else (system, user, the start_ids themselves) the
    label is -100, which the loss skips. Every reply in the chat, not just the first.
    See lesson sections 4 and 5.
    """
    # 1. labels = [-100] * len(ids), inside = False, i = 0
    # 2. While i < len(ids):
    #      If not inside and ids[i : i + len(start_ids)] == start_ids:
    #          inside = True, i += len(start_ids), continue   (skip the header itself)
    #      If inside: labels[i] = ids[i], and if ids[i] == end_id: inside = False
    #      i += 1
    # 3. Return labels
    raise NotImplementedError("Exercise 3: assistant_mask")


def pack(examples, max_len):
    """Exercise 4. Put several short examples into one row, so less of each batch is padding.

    In plain words: examples is a list of (ids, labels) pairs. Fill a row with whole examples,
    one after another, while they fit in max_len tokens; when the next one doesn't fit, start a
    new row. Never split an example across rows. An example longer than max_len is cut to
    max_len and gets a row of its own. Return the rows as (ids, labels) pairs. See lesson
    section 6.
    """
    # 1. rows = [], row_ids = [], row_labels = []
    # 2. For ids, labels in examples:
    #      ids, labels = ids[:max_len], labels[:max_len]
    #      If row_ids isn't empty and len(row_ids) + len(ids) > max_len:
    #          append (row_ids, row_labels) to rows, and start both again as []
    #      row_ids = row_ids + ids, row_labels = row_labels + labels
    # 3. After the loop, if row_ids isn't empty, append the last row
    # 4. Return rows
    raise NotImplementedError("Exercise 4: pack")


def parse_reply(text):
    """Exercise 5. Read a reply in the format, or None if it isn't in the format.

    In plain words: after trimming spaces and newlines from the ends, a good reply is exactly
    two lines: the first starts "Plain: ", the second "Removed: ", and neither is empty after
    that. Return {"plain": the rewrite, "removed": the buzzwords as a list}: lowercased, split on
    commas, spaces trimmed, and [] when the line says "none" (any capitals). Anything else, such
    as a third line, text before "Plain: ", or a missing "Removed: ", gives None.
    See lesson section 2.
    """
    # 1. lines = text.strip().split("\n"). If len(lines) != 2: return None
    # 2. If lines[0] doesn't start with "Plain: " or lines[1] with "Removed: ": return None
    # 3. plain = lines[0][len("Plain: "):].strip(), and removed the same way from lines[1].
    #    If either is empty: return None
    # 4. If removed.lower() == "none": return {"plain": plain, "removed": []}
    # 5. Otherwise the list: [r.strip().lower() for r in removed.split(",") if r.strip()]
    raise NotImplementedError("Exercise 5: parse_reply")


def format_report(replies, prompts, buzzwords):
    """Exercise 6. How often a model's replies follow the format, as shares from 0 to 1.

    In plain words: each reply is {"text": what the model wrote, "stopped": True if it ended
    its reply itself, False if it ran out of tokens}; each prompt is the jargon it was asked to
    rewrite. A reply follows the format if parse_reply reads it and the model stopped. Its
    Removed line is exactly right if it follows the format and its list equals
    found_buzzwords(prompt, buzzwords). Return format_rate, stop_rate and removed_exact_rate,
    and n, the number of replies. See lesson section 9.
    """
    # 1. formatted = stopped = exact = 0
    # 2. For reply, prompt in zip(replies, prompts):
    #      parsed = parse_reply(reply["text"])
    #      good = parsed is not None and reply["stopped"]
    #      Add 1 to formatted if good, to stopped if reply["stopped"], and to exact if good
    #      and parsed["removed"] == found_buzzwords(prompt, buzzwords)
    # 3. n = len(replies). Return {"format_rate": formatted / n, "stop_rate": stopped / n,
    #    "removed_exact_rate": exact / n, "n": n}
    raise NotImplementedError("Exercise 6: format_report")

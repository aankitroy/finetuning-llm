"""M10 exercises: reference solutions."""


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
    removed = found_buzzwords(pair["jargon"], buzzwords)
    return f"Plain: {pair['plain']}\nRemoved: {', '.join(removed) if removed else 'none'}"


def build_chat(pairs, system, buzzwords):
    messages = [{"role": "system", "content": system}]
    for pair in pairs:
        messages.append({"role": "user", "content": pair["jargon"]})
        messages.append({"role": "assistant", "content": format_reply(pair, buzzwords)})
    return {"messages": messages}


def assistant_mask(ids, start_ids, end_id):
    labels = [-100] * len(ids)
    inside = False
    i = 0
    while i < len(ids):
        if not inside and ids[i : i + len(start_ids)] == start_ids:
            inside = True
            i += len(start_ids)
            continue
        if inside:
            labels[i] = ids[i]
            if ids[i] == end_id:
                inside = False
        i += 1
    return labels


def pack(examples, max_len):
    rows = []
    row_ids, row_labels = [], []
    for ids, labels in examples:
        ids, labels = ids[:max_len], labels[:max_len]
        if row_ids and len(row_ids) + len(ids) > max_len:
            rows.append((row_ids, row_labels))
            row_ids, row_labels = [], []
        row_ids = row_ids + ids
        row_labels = row_labels + labels
    if row_ids:
        rows.append((row_ids, row_labels))
    return rows


def parse_reply(text):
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


def format_report(replies, prompts, buzzwords):
    formatted = stopped = exact = 0
    for reply, prompt in zip(replies, prompts, strict=True):
        parsed = parse_reply(reply["text"])
        good = parsed is not None and reply["stopped"]
        formatted += good
        stopped += reply["stopped"]
        exact += good and parsed["removed"] == found_buzzwords(prompt, buzzwords)
    n = len(replies)
    return {
        "format_rate": formatted / n,
        "stop_rate": stopped / n,
        "removed_exact_rate": exact / n,
        "n": n,
    }

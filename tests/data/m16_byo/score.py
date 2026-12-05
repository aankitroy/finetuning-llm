def score(reply, gold):
    """1.0 when the reply is the word in capitals, else 0.0."""
    return float(reply.strip() == gold)

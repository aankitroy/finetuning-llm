"""M18 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

These are about how a model listens: how many spectrogram frames a clip makes (1), making every
clip exactly 30 seconds (2), turning a transcript into the words to score (3), counting the
wrong words (4), the labels the decoder learns from (5), and which half of the model to train (6).
train.py uses all six.

Check your work any time with:  make check M=18
Stuck?  make hint M=18 EX=1  (a nudge, logged on your dashboard)
"""

import re  # noqa: F401  (exercise 3 uses it)

import numpy as np  # noqa: F401  (exercise 2 uses it)

# --- your exercises ---


def n_frames(seconds, sample_rate, hop_length):
    """Exercise 1. How many spectrogram frames a clip of this many seconds makes.

    In plain words: the clip has seconds * sample_rate samples. The spectrogram takes one frame
    every hop_length samples. Whisper: 16000 samples a second, a frame every 160 samples (10 ms),
    so 30 seconds is 3000 frames. See lesson section 2.
    """
    # 1. samples = round(seconds * sample_rate)
    # 2. Return samples // hop_length
    raise NotImplementedError("Exercise 1: n_frames")


def pad_or_trim(audio, n_samples):
    """Exercise 2. The clip made exactly n_samples long.

    In plain words: Whisper always hears 30 seconds (480,000 samples). A shorter clip gets
    silence (zeros) added at the end; a longer one is cut. Return a new array of the same dtype;
    don't change the one you were given. See lesson section 3.
    """
    # 1. If len(audio) >= n_samples: return audio[:n_samples].copy()
    # 2. silence = np.zeros(n_samples - len(audio), dtype=audio.dtype)
    # 3. Return np.concatenate([audio, silence])
    raise NotImplementedError("Exercise 2: pad_or_trim")


def normalize(text):
    """Exercise 3. The words to score, so only real mistakes count.

    In plain words: lowercase everything; delete _ - . and ' (so Q4_K_M, Q4-KM and Q4KM are all
    "q4km", and llama.cpp is "llamacpp"); turn everything else that isn't a letter or a digit
    into a space; split into words. See lesson section 5.
    """
    # 1. text = text.lower()
    # 2. text = re.sub(r"[_\-.']", "", text)
    # 3. text = re.sub(r"[^a-z0-9]+", " ", text)
    # 4. Return text.split()
    raise NotImplementedError("Exercise 3: normalize")


def word_errors(ref, hyp):
    """Exercise 4. How many words are wrong: the edit distance between two lists of words.

    In plain words: the fewest substitutions, deletions and insertions that turn ref (what was
    said) into hyp (what the model wrote). Fill a table where d[i][j] is the distance between
    the first i words of ref and the first j words of hyp. WER is the total of these over every
    clip, divided by the number of words said. See lesson section 5.
    """
    # 1. d = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    # 2. For i in range(len(ref) + 1): d[i][0] = i      (delete all i words)
    #    For j in range(len(hyp) + 1): d[0][j] = j      (insert all j words)
    # 3. For i from 1 to len(ref), and j from 1 to len(hyp):
    #        cost = 0 if ref[i - 1] == hyp[j - 1] else 1
    #        d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    # 4. Return d[len(ref)][len(hyp)]
    raise NotImplementedError("Exercise 4: word_errors")


def transcript_labels(ids, sot_id, length):
    """Exercise 5. The decoder's labels for one transcript, padded to length.

    In plain words: ids is the whole transcript as the tokenizer writes it: the start token
    (sot_id), then language, task and no-timestamps tokens, the words, and the end token. The
    model puts the start token in front by itself when it shifts the labels right, so the
    labels leave it out. Pad with -100 (the loss skips those) up to length. Raise ValueError if
    ids doesn't start with sot_id, or if what's left is longer than length. See lesson section 4.
    """
    # 1. If not ids or ids[0] != sot_id: raise ValueError("...")
    # 2. labels = list(ids[1:])
    # 3. If len(labels) > length: raise ValueError("...")
    # 4. Return labels + [-100] * (length - len(labels))
    raise NotImplementedError("Exercise 5: transcript_labels")


def is_trainable(param_name):
    """Exercise 6. Whether training changes this parameter: the decoder yes, the encoder no.

    In plain words: Whisper's encoder (names starting "model.encoder.") turns sound into vectors
    and already does that well, so it stays frozen. The decoder (names starting
    "model.decoder.") writes the words, which is where "Jason" becomes "JSON". proj_out, the
    last layer that picks each next token, belongs to the decoder too. See lesson section 7.
    """
    # 1. Return param_name.startswith("model.decoder.") or param_name.startswith("proj_out.")
    raise NotImplementedError("Exercise 6: is_trainable")

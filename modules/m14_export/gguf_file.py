"""The parts of M14 the course gives you: reading adapters, the `gguf` package's writing calls,
and running llama.cpp's programs. Your exercises decide what goes into the file; this puts it
there.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

TOOLS = ("llama-quantize", "llama-server", "llama-tokenize")
SETTERS = {  # your gguf_settings' keys -> the GGUFWriter call that stores each one
    "context_length": "add_context_length",
    "embedding_length": "add_embedding_length",
    "block_count": "add_block_count",
    "feed_forward_length": "add_feed_forward_length",
    "head_count": "add_head_count",
    "head_count_kv": "add_head_count_kv",
    "rope_freq_base": "add_rope_freq_base",
    "layer_norm_rms_epsilon": "add_layer_norm_rms_eps",
}
END = "<|endoftext|>"  # Qwen's end-of-text token: also its padding and its (unused) start token


class MissingTool(Exception):
    """A llama.cpp program isn't installed."""


def llama_tools() -> dict[str, str]:
    """Where each llama.cpp program is, or a plain message saying how to install them."""
    found = {name: shutil.which(name) for name in TOOLS}
    missing = [name for name, path in found.items() if not path]
    if missing:
        raise MissingTool(
            f"M14 needs llama.cpp's programs ({', '.join(missing)} not found). Install them with "
            "`brew install llama.cpp`, then run this again."
        )
    return found


def load_adapter(folder: Path):
    """An adapter's numbers ({name: array}, float32) and its scale, from M10's or M12's folder."""
    import mlx.core as mx

    folder = Path(folder)
    config = json.loads((folder / "adapter_config.json").read_text())
    weights = mx.load(str(folder / "adapters.safetensors"))
    return weights, float(config["lora_parameters"]["scale"])


def write_gguf(path: Path, tensors: dict, settings: dict, vocab: tuple | None,
               chat_template: str | None, name: str) -> None:  # fmt: skip
    """Write a GGUF file: the settings, the vocabulary (if given) and the tensors, as numpy
    arrays already named the llama.cpp way (float16 for matrices, float32 for vectors)."""
    import gguf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    w = gguf.GGUFWriter(str(tmp), "qwen2")
    w.add_name(name)
    for key, value in settings.items():
        if key not in SETTERS:
            raise KeyError(f"gguf_settings returned {key!r}, which isn't one of {list(SETTERS)}")
        getattr(w, SETTERS[key])(value)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    if vocab is not None:
        tokens, types, merges = vocab
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre("qwen2")
        w.add_token_list(tokens)
        w.add_token_types([int(t) for t in types])
        w.add_token_merges(merges)
        end = tokens.index(END)
        w.add_eos_token_id(end)
        w.add_pad_token_id(end)
        w.add_bos_token_id(end)
        w.add_add_bos_token(False)
    if chat_template:
        w.add_chat_template(chat_template)
    for tensor_name, array in tensors.items():
        w.add_tensor(tensor_name, array)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    tmp.replace(path)  # only a finished file gets the real name


def llama_tokenize(gguf_path: Path, text: str) -> list[int]:
    """The token ids llama.cpp gives text, with the vocabulary in the GGUF file."""
    out = subprocess.run(
        ["llama-tokenize", "-m", str(gguf_path), "--stdin", "--ids", "--log-disable",
         "--no-escape"],
        input=text, capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(out.stdout.strip().splitlines()[-1])


class ServerFailed(Exception):
    """llama-server didn't start, or stopped answering."""


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """One llama-server running one GGUF file, for as long as the `with` block lasts.

    with Server("rewrite-q8_0.gguf", log=Path("server.log")) as srv:
        srv.chat([{"role": "user", "content": "Hi"}], max_tokens=20)
    """

    def __init__(self, path: Path, log: Path, timeout: float = 300, context: int = 4096,
                 parallel: int | None = None):  # fmt: skip
        self.path, self.log, self.timeout, self.context = Path(path), Path(log), timeout, context
        self.parallel = parallel  # slots: requests served at once, sharing the context (M15)
        self.port = _free_port()
        self.proc = None

    def __enter__(self):
        import time

        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "w") as f:
            self.proc = subprocess.Popen(self.command(), stdout=f, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    self._fail(f"llama-server stopped while loading {self.path.name}")
                try:
                    if self._get("/health").get("status") == "ok":
                        return self
                except OSError:
                    pass  # not listening yet, or still loading (it answers 503 until ready)
                time.sleep(0.5)
            self._fail(f"llama-server didn't get ready within {self.timeout:.0f}s")
        except BaseException:  # anything at all while waiting, Ctrl-C too: never leave it running
            self.stop()
            raise

    def command(self) -> list[str]:
        cmd = ["llama-server", "-m", str(self.path), "--host", "127.0.0.1", "--port",
               str(self.port), "-c", str(self.context), "-ngl", "99"]  # fmt: skip
        if self.parallel:  # each slot its own share of the context, whatever the default
            cmd += ["-np", str(self.parallel), "--no-kv-unified"]
        return cmd

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self):
        """Start it outside a `with` block (a notebook keeps it across cells); stop() ends it,
        and so does Python exiting (a kernel restart)."""
        import atexit

        atexit.register(self.stop)
        return self.__enter__()

    def __exit__(self, *exc):
        self.stop()
        return False

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def _fail(self, why: str):
        self.stop()
        tail = self.log.read_text(errors="replace").splitlines()[-15:] if self.log.exists() else []
        raise ServerFailed(f"{why}. The last lines of its log ({self.log}):\n" + "\n".join(tail))

    def _get(self, route: str) -> dict:
        import urllib.request

        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{route}", timeout=5) as r:
            return json.loads(r.read())

    def _post(self, route: str, body: dict) -> dict:
        import urllib.request

        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{route}",
                                     json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())
        except OSError as e:
            if self.proc.poll() is not None:
                self._fail(f"llama-server stopped while answering ({e})")
            raise

    def chat(self, messages: list[dict], max_tokens: int) -> dict:
        """A greedy reply, through the chat template stored in the file."""
        r = self._post("/v1/chat/completions", {"messages": messages, "temperature": 0,
                                                "max_tokens": max_tokens})  # fmt: skip
        choice = r["choices"][0]
        return {"text": choice["message"]["content"], "stopped": choice["finish_reason"] == "stop",
                "n_tokens": r["usage"]["completion_tokens"]}  # fmt: skip

    def next_token_logprobs(self, prompt: str, n_probs: int) -> dict[str, float]:
        """The log-probability of each of the n_probs likeliest next tokens, for a plain prompt."""
        r = self._post("/completion", {"prompt": prompt, "n_predict": 1, "n_probs": n_probs,
                                       "temperature": 0})  # fmt: skip
        out = {}
        for cand in r["completion_probabilities"][0]["top_logprobs"]:
            out.setdefault(cand["token"], cand["logprob"])
        return out

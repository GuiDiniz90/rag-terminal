"""Step 6 - Generate: send the prompt to a local LLM through Ollama's HTTP API."""

import json
import os
import urllib.error
import urllib.request
from collections.abc import Iterator

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:7b"


class LLMError(RuntimeError):
    pass


def stream_chat(messages: list[dict[str, str]]) -> Iterator[str]:
    """Yield the answer piece by piece, as the model generates it."""
    url = os.getenv("OLLAMA_URL", DEFAULT_URL).rstrip("/")
    model = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.1,  # stick to the context rather than improvise
            # Ollama truncates prompts that don't fit, so set the window explicitly.
            "num_ctx": 8192,
        },
    }
    request = urllib.request.Request(
        f"{url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            # The stream is one JSON object per line.
            for line in response:
                data = json.loads(line)
                if "error" in data:
                    raise LLMError(f"Ollama error: {data['error']}")
                yield data.get("message", {}).get("content", "")
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        hint = f" Try `ollama pull {model}`." if error.code == 404 else ""
        raise LLMError(f"Ollama returned HTTP {error.code}: {detail}{hint}") from error
    except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
        raise LLMError(
            f"Could not reach Ollama at {url} ({error}). Is it installed and running?"
        ) from error

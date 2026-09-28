#!/usr/bin/env python3
"""Verify SIGTERM checkpoints all block-aligned token buffers before exit."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import sqlite3
import sys
import tempfile
import subprocess
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# A direct child-script invocation does not inherit pytest pythonpath settings.
sys.path.insert(0, str(PROJECT_ROOT))


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("pack_data_stop_candidate", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def slow_documents():
    index = 0
    while True:
        # The iterator is entered only after pack_data installs its stop handlers.
        # Trigger during the first real batch, not after a wall-clock guess.
        if index == 32:
            handler = signal.getsignal(signal.SIGTERM)
            if not callable(handler) or getattr(handler, "__name__", "") != "request_stop":
                raise RuntimeError("SIGTERM handler must be installed before the test signal")
            os.kill(os.getpid(), signal.SIGTERM)
        yield {
            "text": (
                f"Slow checkpoint document {index} contains enough unique educational text "
                "about systems, mathematics, language, and software engineering. "
            ) * 5,
            "id": str(index),
            "source": "web",
        }
        index += 1


def main() -> None:
    module = load_module(PROJECT_ROOT / "pack_data.py")
    module.iter_source = lambda *args, **kwargs: slow_documents()
    # Exercise both ordinary and deliberately slow pre-handler initialization.
    original_tokenizer = module.Tokenizer

    class DelayedTokenizer:
        @staticmethod
        def from_file(path):
            time.sleep(float(os.environ.get("PACK_STOP_TOKENIZER_DELAY_S", "0")))
            return original_tokenizer.from_file(path)

    module.Tokenizer = DelayedTokenizer
    with tempfile.TemporaryDirectory(prefix="pack-stop-") as directory:
        root = Path(directory)
        decontam = root / "decontam.sqlite"
        connection = sqlite3.connect(decontam)
        connection.execute("CREATE TABLE ngrams (hash BLOB PRIMARY KEY)")
        connection.commit()
        connection.close()
        output = root / "out"
        previous_argv = sys.argv[:]
        previous_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        sys.argv = [
            str(Path(module.__file__)),
            "--source", "web",
            "--tokenizer-dir", str(PROJECT_ROOT / "artifacts/tokenizer"),
            "--output-dir", str(output),
            "--dedup-db", str(root / "dedup.sqlite"),
            "--decontam-db", str(decontam),
            "--target-tokens", str(1000 * 2049),
            "--validation-tokens", str(100 * 2049),
            "--shard-tokens", str(100 * 2049),
            "--holdout-modulus", "10",
            "--workers", "6",
            "--batch-docs", "64",
        ]
        try:
            module.main()
        except SystemExit as error:
            if error.code != 130:
                raise
        finally:
            sys.argv = previous_argv
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)

        progress = json.loads((output / "web/progress.json").read_text())
        if not progress.get("checkpointed_stop"):
            raise RuntimeError(f"missing checkpointed stop receipt: {progress}")
        split_tokens = {}
        for split, key in (("train-npy", "train_tokens"), ("val-npy", "val_tokens")):
            count = sum(
                int(np.load(path, mmap_mode="r", allow_pickle=False).size)
                for path in (output / "web" / split).glob("*.npy")
            )
            split_tokens[split] = count
            if count != progress[key] or count % 2049:
                raise RuntimeError(f"checkpoint mismatch for {split}: files={count}, progress={progress[key]}")
        print(json.dumps({"passed": True, "progress": progress, "split_tokens": split_tokens}, sort_keys=True))


def run_isolated(delay: str) -> None:
    env = os.environ.copy()
    env["PACK_STOP_TOKENIZER_DELAY_S"] = delay
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert result.returncode == 0, f"child exit={result.returncode}\n{result.stdout}\n{result.stderr}"
    receipt = json.loads(result.stdout.strip().splitlines()[-1])
    assert receipt["passed"] and receipt["progress"]["checkpointed_stop"]
    assert sum(receipt["split_tokens"].values()) > 0


def test_sigterm_checkpoints_block_aligned_buffers() -> None:
    run_isolated("0")


def test_sigterm_waits_for_handler_after_slow_tokenizer_initialization() -> None:
    run_isolated("0.4")


if __name__ == "__main__":
    main()

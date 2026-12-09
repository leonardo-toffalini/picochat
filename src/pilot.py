"""Pilot: run the same 15 article sections through several models to compare quality cheaply.

Usage (from the repo root):
    uv run src/pilot.py submit    # creates one batch per model
    uv run src/pilot.py collect   # downloads finished batches into data/pilot/<model>.jsonl

OPENAI_API_KEY is read from .env (gitignored) if it isn't already set in the shell.

Reuses generate_instruct_dataset.py without changing it.
"""

import json
import os
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

# must run before importing the generator: it builds its OpenAI client at import time
# shortcut: plain KEY=value lines only (no multiline or escaped values); switch to python-dotenv if .env grows
if Path(".env").exists():
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.strip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))

import generate_instruct_dataset as gen
from utils import write_json, write_jsonl

MODELS = ["gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"]
# where src/scrape_wiki_category.py writes one file per article section
SECTIONS_PATH = Path("data/sections")
SEED_TASKS_PATH = Path("seed_instructions.jsonl")
PILOT_ROOT = Path("data/pilot")
NUM_PROMPTS = 15
NUM_SEED_EXAMPLES = 5
RANDOM_SEED = 42  # same sections + seed examples for every model
MIN_SECTION_LENGTH = 50
MAX_SECTION_LENGTH = 15000  # ~4k tokens, keeps input cost predictable
MAX_COMPLETION_TOKENS = 6000  # hard cap on output, reasoning included


def usable_sections(sections_path: Path) -> list[str]:
    return sorted(
        p.name
        for p in sections_path.iterdir()
        if p.is_file()
        and MIN_SECTION_LENGTH
        <= len(p.read_text(encoding="utf-8").strip())
        <= MAX_SECTION_LENGTH
    )


def build_pilot_tasks(model: str, sections_path: Path) -> tuple[list[dict], dict]:
    rng = random.Random(RANDOM_SEED)
    seed_data = gen.load_seed_instruction_data(SEED_TASKS_PATH)
    tasks, task_metadata = [], {}
    # each section at most once (sampling without replacement), unlike the generator's random picks
    for idx, name in enumerate(rng.sample(usable_sections(sections_path), NUM_PROMPTS)):
        context = (sections_path / name).read_text(encoding="utf-8").strip()
        custom_id = f"pilot-{model}-{idx:02d}"
        tasks.append(
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "messages": [
                        {
                            "role": "system",
                            "content": gen.encode_prompt(
                                rng.sample(seed_data, NUM_SEED_EXAMPLES)
                            ),
                        },
                        {"role": "user", "content": context},
                    ],
                    "verbosity": "high",
                    "max_completion_tokens": MAX_COMPLETION_TOKENS,
                },
            }
        )
        # same keys the generator uses, so gen.handle_completed_batch can parse results
        task_metadata[custom_id] = {
            "wiki_topic_path": name,
            "source_heading": context.splitlines()[0],
            "wiki_char_length": len(context),
            "num_seed_examples": NUM_SEED_EXAMPLES,
        }
    return tasks, task_metadata


def submit():
    if not SECTIONS_PATH.is_dir() or len(usable_sections(SECTIONS_PATH)) < NUM_PROMPTS:
        sys.exit(
            f"Need at least {NUM_PROMPTS} sections of {MIN_SECTION_LENGTH}-"
            f"{MAX_SECTION_LENGTH} characters in {SECTIONS_PATH}/. Scrape them first:\n"
            "  uv run src/scrape_wiki_category.py"
        )
    # fail fast on a wrong model id, before any batch is created
    for model in MODELS:
        gen.client.models.retrieve(model)
    # build every batch before submitting any, so a failure can't leave a partial pilot
    built = {model: build_pilot_tasks(model, SECTIONS_PATH) for model in MODELS}
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    for model, (tasks, task_metadata) in built.items():
        batch_dir = PILOT_ROOT / f"batch_{timestamp}_{model}"
        tasks_path = batch_dir / "tasks.jsonl"
        write_jsonl(tasks, tasks_path)
        batch_job, input_file_id = gen.submit_batch_job(tasks_path, "24h")
        write_json(
            {
                "batch_id": batch_job.id,
                "input_file_id": input_file_id,
                "tasks_file": str(tasks_path),
                "task_metadata": task_metadata,
                "model_name": model,
                "created_at": datetime.now(UTC).isoformat(),
                "random_seed": RANDOM_SEED,
            },
            batch_dir / "metadata.json",
        )
        print(f"Submitted {model}: batch {batch_job.id} ({len(tasks)} tasks)")


def collect():
    for path in sorted(PILOT_ROOT.glob("batch_*/metadata.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if "result_file" in metadata:
            continue  # already collected; collecting again would append duplicates
        batch_job = gen.client.batches.retrieve(metadata["batch_id"])
        print(f"{metadata['model_name']}: {batch_job.status}")
        gen.handle_completed_batch(
            batch_job,
            metadata,
            path.parent,
            PILOT_ROOT / f"{metadata['model_name']}.jsonl",
        )


if __name__ == "__main__":
    commands = {"submit": submit, "collect": collect}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("usage: uv run src/pilot.py submit|collect")
    commands[sys.argv[1]]()

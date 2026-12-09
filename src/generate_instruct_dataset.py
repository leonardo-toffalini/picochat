import json
import os
import random
import re
import string
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from openai import OpenAI

from utils import append_jsonl, ensure_parent_dir, write_json, write_jsonl

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
# fixed, so the section order (and therefore every slice) is the same on every run
SECTION_ORDER_SEED = 0


def encode_prompt(prompt_instructions: List[dict]):
    prompt_path = Path("src/master_prompt.txt")
    prompt = prompt_path.read_text(encoding="utf-8") + "\n"
    prompt = re.sub("{NUM_EXAMPLES}", str(len(prompt_instructions)), prompt)

    for idx, task_dict in enumerate(prompt_instructions):
        instruction = task_dict["instruction"]
        output = task_dict["output"]
        instruction = re.sub(r"\s+", " ", instruction).strip().rstrip(":")
        prompt += "###\n"
        prompt += f"*{idx + 1}.* Instruction: {instruction}\n"
        prompt += f"*{idx + 1}.* Output: {output}\n"

    prompt += "###\n"
    return prompt


def find_word_in_string(w: str, s: str):
    return re.compile(r"\b({0})\b".format(w), flags=re.IGNORECASE).search(s)


def post_process_gpt_response(response: str):
    if response is None:
        return []
    # split on ### or on a blank line that starts a new task, but not on a blank line
    # between a task's Instruction and Output (some models put one there)
    raw_instructions = re.split(
        r"###|\n\s*\n(?=\s*(?:\*?\d+\.\*?\s*)?Instruction:)", response
    )
    instructions = []
    for inst in raw_instructions:
        splitted_data = re.split(r"(Instruction|Output):", inst)
        if len(splitted_data) != 5:
            continue
        inst_text = splitted_data[2].strip().split("\n")[0]
        output = splitted_data[4].strip()
        if len(inst_text.split()) <= 3 or len(inst_text.split()) > 150:
            continue
        if inst_text[0] in string.punctuation:
            continue
        if not inst_text[0].isascii():
            continue
        instructions.append({"instruction": inst_text, "input": "", "output": output})
    return instructions


def load_seed_instruction_data(seed_tasks_path: Path) -> List[dict]:
    with seed_tasks_path.open("r", encoding="utf-8") as fp:
        seed_tasks = [json.loads(line) for line in fp]
    instruction_data = []
    for task in seed_tasks:
        instance = task["instances"][0]
        if instance["input"] == "":
            instruction_data.append(
                {"instruction": task["instruction"], "output": instance["output"]}
            )
    return instruction_data


def build_batch_tasks(
    seed_instruction_data: List[dict],
    wiki_articles_path: Path,
    wiki_article_titles: List[str],
    num_sample_instructions: int,
    num_batch_prompts: int,
    model_name: str,
    min_wiki_length: int,
    rng: random.Random,
    slice_start: int = 0,
) -> Tuple[List[dict], Dict[str, dict]]:
    tasks = []
    metadata: Dict[str, dict] = {}
    batch_prefix = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

    contexts = {}
    for title in sorted(wiki_article_titles):
        text = (wiki_articles_path / title).read_text(encoding="utf-8").strip()
        if len(text) >= min_wiki_length:
            contexts[title] = text
    if not contexts:
        raise ValueError(
            f"No wiki section in {wiki_articles_path} has at least {min_wiki_length} characters."
        )
    # Shuffle the sections in a fixed order (same every run), then take the slice
    # [slice_start, slice_start + num_batch_prompts). Consecutive slices never overlap,
    # so a run too big for one batch can be split into several without repeating sections.
    order = sorted(contexts)
    random.Random(SECTION_ORDER_SEED).shuffle(order)
    chosen = order[slice_start : slice_start + num_batch_prompts]
    if not chosen:
        raise ValueError(
            f"slice_start={slice_start} is past the last section ({len(order)} sections)."
        )
    slice_end = slice_start + len(chosen)
    print(f"Using sections {slice_start}-{slice_end - 1} of {len(order)}.")
    if slice_end < len(order):
        print(f"Next batch: set slice_start = {slice_end}.")
    else:
        print("This slice reaches the last section.")

    for idx, wiki_topic_path in enumerate(chosen):
        wiki_context = contexts[wiki_topic_path]
        prompt_instructions = rng.sample(seed_instruction_data, num_sample_instructions)
        custom_id = f"instruct-{batch_prefix}-{idx:04d}-{uuid.uuid4().hex[:6]}"
        task_body = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": encode_prompt(prompt_instructions)},
                {"role": "user", "content": wiki_context},
            ],
            "verbosity": "high",
        }
        tasks.append(
            {
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": task_body,
            }
        )
        metadata[custom_id] = {
            "wiki_topic_path": wiki_topic_path,
            # first line of a section file is its heading path; becomes the dataset's source_topic
            "source_heading": wiki_context.splitlines()[0],
            "wiki_char_length": len(wiki_context),
            "num_seed_examples": num_sample_instructions,
        }
    return tasks, metadata


def submit_batch_job(tasks_path: Path, completion_window: str) -> Tuple[dict, str]:
    with tasks_path.open("rb") as task_file:
        uploaded_file = client.files.create(file=task_file, purpose="batch")
    batch_job = client.batches.create(
        input_file_id=uploaded_file.id,
        endpoint="/v1/chat/completions",
        completion_window=completion_window,
        metadata={"source": "wiki_scrape_dataset"},
    )
    return batch_job, uploaded_file.id


def wait_for_batch_job(batch_id: str, poll_interval: int, timeout: int | None) -> dict:
    deadline = time.time() + timeout if timeout and timeout > 0 else None
    while True:
        batch_job = client.batches.retrieve(batch_id)
        status = batch_job.status
        print(f"[{datetime.now(timezone.utc).isoformat()}] Batch {batch_id}: {status}")
        if status in {"completed", "failed", "cancelled", "expired"}:
            return batch_job
        if deadline and time.time() > deadline:
            raise TimeoutError(f"Timed out waiting for batch {batch_id} to finish.")
        time.sleep(poll_interval)


def download_batch_results(output_file_id: str, target_path: Path):
    ensure_parent_dir(target_path)
    result_bytes = client.files.content(output_file_id).content
    with target_path.open("wb") as fp:
        fp.write(result_bytes)
    return target_path


def parse_batch_results(result_file: Path, task_metadata: Dict[str, dict]):
    successful: List[dict] = []
    failed: List[dict] = []
    with result_file.open("r", encoding="utf-8") as fp:
        for line in fp:
            payload = json.loads(line)
            custom_id = payload.get("custom_id")
            # error-file lines can have "response": null and the reason in "error"
            response = payload.get("response") or {}
            status_code = response.get("status_code")
            if status_code != 200:
                failed.append(
                    {
                        "custom_id": custom_id,
                        "status_code": status_code,
                        "error": response.get("body") or payload.get("error"),
                    }
                )
                continue
            message_content = response["body"]["choices"][0]["message"]["content"]
            instructions = post_process_gpt_response(message_content)
            task = task_metadata.get(custom_id, {})
            # heading path like "Huns > Society and culture"; older batches only stored the file name
            source_topic = task.get("source_heading", task.get("wiki_topic_path"))
            for inst in instructions:
                inst["source_topic"] = source_topic
                successful.append(inst)
    return successful, failed


def handle_completed_batch(
    batch_job: dict,
    metadata: dict,
    batch_dir: Path,
    dataset_output_path: Path,
) -> Tuple[List[dict], List[dict]]:
    if batch_job.status != "completed":
        print(f"Batch {batch_job.id} not completed (status={batch_job.status}).")
        return [], []
    if metadata.get("result_file"):
        print(
            f"Batch {batch_job.id} was already collected into "
            f"{metadata.get('last_dataset_output')}; skipping to avoid duplicates. "
            f"Remove 'result_file' from {batch_dir / 'metadata.json'} to collect again."
        )
        return [], []
    result_file = batch_dir / "results.jsonl"
    instructions, failed = [], []
    # successful requests are in the output file, failed ones in a separate error file
    for file_id, path in (
        (batch_job.output_file_id, result_file),
        (batch_job.error_file_id, batch_dir / "errors.jsonl"),
    ):
        if not file_id:
            continue
        download_batch_results(file_id, path)
        ok, bad = parse_batch_results(path, metadata["task_metadata"])
        instructions += ok
        failed += bad
    if instructions:
        append_jsonl(instructions, dataset_output_path)
        print(f"Appended {len(instructions)} instructions to {dataset_output_path}")
    if failed:
        failed_path = batch_dir / "failed_tasks.json"
        write_json({"failed": failed}, failed_path)
        print(f"{len(failed)} tasks failed. Details at {failed_path}")
    metadata.update(
        {
            "result_file": str(result_file),
            "last_dataset_output": str(dataset_output_path),
            "last_instruction_count": len(instructions),
            "last_failed_count": len(failed),
            "last_processed_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    write_json(metadata, batch_dir / "metadata.json")
    return instructions, failed


def submit_workflow(config: dict):
    random_seed = config.get("random_seed") or time.time()
    rng = random.Random(random_seed)

    seed_tasks_path = Path(config["seed_tasks_path"])
    wiki_articles_path = Path(config["wiki_articles_path"])

    seed_data = load_seed_instruction_data(seed_tasks_path)
    num_sample_instructions = config["num_sample_instructions"]
    if len(seed_data) < num_sample_instructions:
        raise ValueError("num_sample_instructions exceeds available seed instructions.")
    # only *.md: skips files like macOS's .DS_Store, which isn't text and would crash the read
    wiki_article_titles = [p.name for p in wiki_articles_path.glob("*.md")]
    tasks, task_metadata = build_batch_tasks(
        seed_instruction_data=seed_data,
        wiki_articles_path=wiki_articles_path,
        wiki_article_titles=wiki_article_titles,
        num_sample_instructions=num_sample_instructions,
        num_batch_prompts=config["num_batch_prompts"],
        model_name=config["model_name"],
        min_wiki_length=config["min_wiki_length"],
        rng=rng,
        slice_start=config.get("slice_start", 0),
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    batch_dir = Path(config["batch_root"]).expanduser().resolve() / f"batch_{timestamp}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = batch_dir / "tasks.jsonl"
    write_jsonl(tasks, tasks_path)

    batch_job, input_file_id = submit_batch_job(tasks_path, config["completion_window"])
    print(f"Submitted batch {batch_job.id} with {len(tasks)} tasks.")

    metadata = {
        "batch_id": batch_job.id,
        "input_file_id": input_file_id,
        "tasks_file": str(tasks_path),
        "task_metadata": task_metadata,
        "model_name": config["model_name"],
        "seed_tasks_path": str(seed_tasks_path.resolve()),
        "wiki_articles_path": str(wiki_articles_path.resolve()),
        "num_sample_instructions": num_sample_instructions,
        "num_batch_prompts": config["num_batch_prompts"],
        "slice_start": config.get("slice_start", 0),
        "completion_window": config["completion_window"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": random_seed,
    }
    metadata_path = batch_dir / "metadata.json"
    write_json(metadata, metadata_path)
    print(f"Saved batch metadata to {metadata_path}")

    if config.get("wait_for_completion"):
        waited_batch = wait_for_batch_job(
            batch_job.id,
            config.get("poll_interval", 30),
            config.get("timeout"),
        )
        handle_completed_batch(
            waited_batch,
            metadata,
            batch_dir,
            Path(config["dataset_output_path"]),
        )
    return metadata_path


def collect_workflow(config: dict):
    metadata_path = Path(config["metadata_path"]).expanduser().resolve()
    if not metadata_path.exists():
        raise FileNotFoundError(f"{metadata_path} does not exist.")
    with metadata_path.open("r", encoding="utf-8") as fp:
        metadata = json.load(fp)
    batch_id = metadata["batch_id"]
    if config.get("wait_for_completion"):
        batch_job = wait_for_batch_job(
            batch_id,
            config.get("poll_interval", 30),
            config.get("timeout"),
        )
    else:
        batch_job = client.batches.retrieve(batch_id)
        print(f"Batch {batch_id} status: {batch_job.status}")
    batch_dir = metadata_path.parent
    handle_completed_batch(
        batch_job,
        metadata,
        batch_dir,
        Path(config["dataset_output_path"]),
    )


def main():
    run_submit = True
    run_collect = False

    submit_config = {
        "seed_tasks_path": "seed_instructions.jsonl",
        "wiki_articles_path": "data/sections",
        "num_sample_instructions": 5,
        # data/sections has 948 sections; one batch for all of them exceeded the queue limit,
        # so submit 4 batches of 240: slice_start = 0, 240, 480, 720 (wait for each to finish)
        "num_batch_prompts": 240,
        "slice_start": 0,
        "model_name": "gpt-6.2-sol",  # chosen from the pilot (src/pilot.py)
        "min_wiki_length": 50,
        "completion_window": "24h",
        "batch_root": "data/batches",
        "dataset_output_path": "data/generated_instructions.jsonl",
        "random_seed": None,
        "wait_for_completion": False,
        "poll_interval": 30,
        "timeout": 3600,
    }

    # change the metadata_path to the correct path to the batch you want to collect
    collect_config = {
        "metadata_path": "data/batches/batch_20251203-175913/metadata.json",
        "dataset_output_path": "data/generated_instructions.jsonl",
        "wait_for_completion": True,
        "poll_interval": 30,
        "timeout": 3600,
    }

    metadata_path = None
    if run_submit:
        metadata_path = submit_workflow(submit_config)
    if run_collect:
        if metadata_path is not None:
            collect_config["metadata_path"] = str(metadata_path)
        collect_workflow(collect_config)


if __name__ == "__main__":
    main()

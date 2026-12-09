# picoChat

## Overview
This project demonstrates how to finetune a base model on bespoke data alpaca style.

Steps:
1. Scrape the wikipedia articles of the topic we want the model to learn (e.g. History of Hungary), split into sections.
2. Dispatch batch api calls to openai following the method presented in the alpaca paper. [1]
3. Finetune a Llama base model on the custom alpaca style dataset with unsloth.ai. [2]
4. Try out the model with ollama

### Scraping wikipedia
`uv run src/scrape_wiki_category.py` uses the `wikipedia-api` python package to
read every article linked from the topic's navigation box
(`Template:History of Hungary`, a list of key articles curated by Wikipedia
editors). Categories are not used: their subcategories quickly drift off-topic.

Each article is split into sections and saved as one file per section under
`data/sections/`. The first line of a file is the heading path (e.g.
`Kingdom of Hungary > Aftermath`) for context. Reference sections (See also,
References, ...) are dropped and very short sections are merged into the
previous one. A section is a better unit for instruction generation than a
whole article: long articles yield proportionally more instructions, and each
prompt stays short and focused.

### Batched instruct data generation
1. export `OPENAI_API_KEY`.
2. Open `src/generate_instruct_dataset.py` and tweak the booleans / config dicts in `main()`:
   - `run_submit` toggles creating and launching a batch.
   - `submit_config` holds the parameters you care about (model, article paths, how many prompts, etc.).
   - `run_collect` + `collect_config` let you fetch a finished batch using the metadata file created during submission.
3. Run `uv run src/generate_instruct_dataset.py`. When `run_submit` is True, artifacts land under `data/batches/batch_<timestamp>/`.
4. Set `run_collect = True` (and point `collect_config["metadata_path"]` to the desired batch) to parse results and append them to `data/generated_instructions.jsonl`.

### Finetuning
The `src/train.ipynb` notebook contains all the fine tuning logic and some description of what the code cell do and why.

### Running your finetuned model
In the training notebook we had the option of saving the finetuned model to the
huggingface hub as a full weights GGUF model. If you saved your model, you can
try it out with your favorite local LLM hosting service, for example: [ollama](https://ollama.com/).

Running your model with ollama is as simple as:
1. Download ollama either with your package manager or with the instructions found on their download site.
2. Start an ollama server by running `ollama serve` in a terminal session.
3. Download and run your model by running `ollama run hf.co/tleo/picochat_all:Q4_K_M` in a new terminal session.

*Note:* If you saved your model in different quantizations, you can change the
suffix after the colon to target the desired quantized model, in the above
example we run the `Q4_K_M` model.

---

## Sources
- wikipedia category: [https://en.wikipedia.org/wiki/Category:History_of_Hungary]
- wikipedia-api python package: [https://github.com/martin-majlis/Wikipedia-API]
- original self instruct dataset: [https://arxiv.org/pdf/2212.10560]
- stanford alpaca: [https://github.com/tatsu-lab/stanford_alpaca]
- openai api: [https://platform.openai.com/docs/overview]
- openai chat completions docs: [https://platform.openai.com/docs/api-reference/chat]
- batch api calls cookbook: [https://cookbook.openai.com/examples/batch_processing]
- fine tuning framework: [https://unsloth.ai/]

## Bibliography
[1] Rohan Taori and Ishaan Gulrajani and Tianyi Zhang and Yann Dubois and
Xuechen Li and Carlos Guestrin and Percy Liang and Tatsunori B. Hashimoto.
Stanford Alpaca: An Instruction-following LLaMA model.

[2] Unsloth AI and Han-Chen, Daniel and Han-Chen, Michael. Unsloth.

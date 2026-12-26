# Research/education only, not medical advice.
# PYTHONPATH is cleared so system-wide packages (e.g. ROS) do not leak into the venv.
PY := env -u PYTHONPATH uv run python
PYTEST := env -u PYTHONPATH uv run --group dev pytest

.PHONY: train-sft eval-extraction train-grpo eval-staging rlhf results setup data data-from-ids synth staging-doc test lint smoke index eval eval-retrieval eval-rag app

setup:            ## create .venv with pinned deps (add GPU extras: make setup GPU=1)
	uv sync --group dev $(if $(GPU),--extra gpu,)

data: synth       ## download ~500 PubMed abstracts + 200 trials, regenerate ID lists, synthesize reports
	$(PY) -m scripts.download_data

data-from-ids: synth  ## re-download exactly the committed ID lists (reproducible)
	$(PY) -m scripts.download_data --from-ids

synth:
	$(PY) -m scripts.make_synthetic --samples 3

staging-doc:
	$(PY) -m scripts.print_staging_table > /dev/null

test:
	$(PYTEST) -q -m "not gpu and not network and not slow"

lint:
	env -u PYTHONPATH uv run --group dev ruff check .

smoke:            ## tiny end-to-end checks (stages are added as they are implemented)
	$(PY) -m scripts.make_synthetic --smoke
	$(PY) -m scripts.download_data --smoke
	$(PY) -m scripts.build_index --smoke
	$(PY) -m scripts.eval_retrieval --smoke --out results/retrieval_eval_smoke.json
	$(PY) -m scripts.eval_rag --smoke
	$(PY) -m scripts.train_sft --method lora --smoke
	$(PY) -m scripts.train_sft --method qlora --smoke
	$(PY) -m scripts.eval_extraction --smoke
	$(PY) -m scripts.train_grpo --smoke
	$(PY) -m scripts.train_staging_sft --smoke
	$(PY) -m scripts.train_grpo --smoke --init-model outputs/staging_sft_smoke/merged --tag sft_grpo
	$(PY) -m scripts.eval_staging --smoke
	$(PY) -m scripts.make_preferences --smoke
	$(PY) -m scripts.train_reward --smoke
	$(PY) -m scripts.train_ppo --smoke
	$(PY) -m scripts.eval_rlhf --smoke

index:            ## build FAISS dense index over the downloaded corpus
	$(PY) -m scripts.build_index

eval-retrieval:
	$(PY) -m scripts.eval_retrieval

eval-rag:
	$(PY) -m scripts.eval_rag --full

train-sft:        ## LoRA and QLoRA on the same data (QLoRA is skipped without CUDA)
	$(PY) -m scripts.train_sft --method lora --full
	$(PY) -m scripts.train_sft --method qlora --full

eval-extraction:
	$(PY) -m scripts.eval_extraction --full

train-grpo:       ## RLVR: GRPO from base, SFT cold start, then GRPO on the SFT model
	$(PY) -m scripts.train_grpo --full
	$(PY) -m scripts.train_staging_sft --full
	$(PY) -m scripts.train_grpo --full --init-model outputs/staging_sft/merged --tag sft_grpo

eval-staging:
	$(PY) -m scripts.eval_staging --full

rlhf:             ## rule-synthesized preferences -> reward model -> PPO -> before/after + hacking checks
	$(PY) -m scripts.make_preferences --full
	$(PY) -m scripts.train_reward --full
	PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $(PY) -m scripts.train_ppo --full
	$(PY) -m scripts.eval_rlhf --full

results:          ## re-render the README results section from results/*.json
	$(PY) -m scripts.render_results

eval: eval-retrieval eval-rag eval-extraction eval-staging

app:              ## Gradio UI with three tabs (RAG / extraction / staging)
	$(PY) app.py

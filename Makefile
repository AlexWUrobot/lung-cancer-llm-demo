# Research/education only, not medical advice.
# PYTHONPATH is cleared so system-wide packages (e.g. ROS) do not leak into the venv.
PY := env -u PYTHONPATH uv run python
PYTEST := env -u PYTHONPATH uv run --group dev pytest

.PHONY: setup data data-from-ids synth staging-doc test lint smoke index eval app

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

index eval app:
	@echo "'$@' is implemented in a later stage"; exit 1

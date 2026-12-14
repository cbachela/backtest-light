PYTHON := python

install:
	uv sync

install-editable:
	uv pip install -e .

format:
	black --line-length 100 src/ tests/

format-check:
	black --line-length 100 --check src/ tests/

test:
	pytest -v tests/

# All 7 models in parallel on the monthly panel with the CLI defaults
# (expanding/60/12 windows, first test 2006-01-01, 100 epochs).

MEMBERS ?= 5
# One-way cost used in training and evaluation; SEED=8 etc. for repeat runs.
COST ?= 0.0025
SEED ?= 7
DEPTH ?= 3
GAMMA ?= 5
# Risk-aversion sweep (gamma 5 is the main run); point and Gaussian models only.
GAMMAS = 0.1 0.5 1 2.5 7.5 10
SWEEP_MODELS = baseline baseline_pto gaussian gaussian_pto
MODELS = equal_weight gaussian gaussian_pto baseline baseline_pto \
         gaussian_ensemble gaussian_ensemble_pto
TRAIN = uv run --no-sync python demo/ml/train.py --panel data/monthly.npz --cost $(COST) --seed $(SEED) --depth $(DEPTH) --risk-aversion $(GAMMA)

experiments:
	$(MAKE) -j$(words $(MODELS)) $(MODELS)
	$(MAKE) compare

# One gamma at a time, its four models in parallel; then the sweep table and figure.
sweep:
	for g in $(GAMMAS); do $(MAKE) -j$(words $(SWEEP_MODELS)) $(SWEEP_MODELS) GAMMA=$$g || exit 1; done
	uv run --no-sync python demo/ml/sweep.py

# Table and plots comparing the newest finished run of each model.
compare:
	uv run --no-sync python demo/ml/compare.py

equal_weight gaussian baseline:
	$(TRAIN) --model $@

gaussian_pto baseline_pto:
	$(TRAIN) --model $(@:_pto=) --no-e2e

gaussian_ensemble:
	$(TRAIN) --model gaussian --members $(MEMBERS)

gaussian_ensemble_pto:
	$(TRAIN) --model gaussian --members $(MEMBERS) --no-e2e

.PHONY: install install-editable format format-check test experiments compare sweep $(MODELS)

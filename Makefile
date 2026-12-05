PY      ?= .venv/bin/python
CLI     ?= .venv/bin/radiocode
MIX     ?= data/assigned/mix_clean.wav

.PHONY: help setup test dft tones demo experiments receive receive-blind all clean

help:
	@echo "make setup        create .venv and install the package (+pytest)"
	@echo "make test         run the unit tests"
	@echo "make dft          validate the direct DFT          -> results/dft"
	@echo "make tones        slide-9 tone test                 -> results/tones"
	@echo "make demo         generate + receive a demo mix     -> data/demo, results/demo_*"
	@echo "make experiments  E1-E3 + extensions                -> results/experiments"
	@echo "make receive MIX=path/to/assigned.wav   recover the instructor's mix"
	@echo "make all          everything above"

setup:
	@if command -v uv >/dev/null; then uv venv -p 3.11 .venv && uv pip install --python $(PY) -e ".[dev]"; \
	else python3 -m venv .venv && $(PY) -m pip install -U pip && $(PY) -m pip install -e ".[dev]"; fi

test:
	$(PY) -m pytest

dft:
	$(CLI) validate-dft

tones:
	$(CLI) verify-tones

demo:
	$(CLI) generate --out data/demo --seed 2026 --noise-snr 5
	$(CLI) receive data/demo/mix_clean.wav --out results/demo_clean --truth data/demo/truth/meta.json
	$(CLI) receive data/demo/mix_noisy.wav --out results/demo_noisy --truth data/demo/truth/meta.json

experiments:
	$(CLI) -v experiment all

receive:
	$(CLI) receive $(MIX) --play

receive-blind:
	$(CLI) receive $(MIX) --phase blind --play

all: test
	$(CLI) all

clean:
	rm -rf results data/demo .pytest_cache

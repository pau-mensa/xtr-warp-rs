VENV    := .venv
PYTHON  := $(VENV)/bin/python
MATURIN := $(VENV)/bin/maturin
PYTEST  := $(VENV)/bin/pytest
VENV_ENV = VIRTUAL_ENV=$(CURDIR)/$(VENV) PATH=$(CURDIR)/$(VENV)/bin:$$PATH

.PHONY: help install install-gpu clean build build-cuda test test-rust test-core test-all

help:	## Show all Makefile targets.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "%-30s %s\n", $$1, $$2}'

install:	## Create a development environment and build the CPU extension.
	@test -d $(VENV) || uv venv $(VENV)
	$(VENV_ENV) uv pip install -e '.[dev]'

install-gpu:	## Install development dependencies and build the CUDA extension.
	@test -d $(VENV) || uv venv $(VENV)
	$(VENV_ENV) uv pip install -e '.[dev]' --config-setting=maturin.build-args=--features=native-python,cuda

clean:	## Clean Rust build artifacts.
	cargo clean

build:	## Build the CPU extension.
	$(VENV_ENV) $(MATURIN) develop --release

build-cuda:	## Build the CUDA extension with the embedded Rust kernels.
	$(VENV_ENV) $(MATURIN) develop --release --features native-python,cuda

test:	## Run all public Python tests.
	$(PYTEST) tests/

test-core test-rust:	## Run the native Rust tests.
	cargo test --release

test-all: test-rust test	## Run the core Rust and public Python tests.

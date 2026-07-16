PYTHON ?= ../.venv/bin/python
EXAMPLE ?= examples/01_vector_add.py

.PHONY: help check environment syntax syntax-interpreter vector-add softmax matmul dump inspect offline-compile offline-inspect source-tour

help:
	@printf '%s\n' \
	  'make environment   Check CUDA, driver, ptxas, PyTorch, and Triton' \
	  'make syntax        Run the basic Triton syntax cases on CUDA' \
	  'make syntax-interpreter Run syntax cases through TRITON_INTERPRET on CPU tensors' \
	  'make vector-add    Run the basic Triton kernel' \
	  'make softmax       Run the fused reduction example' \
	  'make matmul        Run the tiled fp16 tl.dot example' \
	  'make dump          Recompile EXAMPLE and retain TTIR/TTGIR/LLIR/PTX/cubin' \
	  'make inspect       List artifacts; set STAGE=ttir,ttgir,llir,ptx to print one' \
	  'make offline-compile Compile vector add for sm_89 without CUDA driver initialization' \
	  'make offline-inspect Inspect artifacts from offline-compile' \
	  'make source-tour   Print the installed Triton compiler source entry points' \
	  'make check         Syntax-check examples and tools'

check:
	$(PYTHON) -m compileall -q examples tools

environment:
	$(PYTHON) examples/00_environment.py

syntax:
	$(PYTHON) examples/00_syntax_cases.py

syntax-interpreter:
	TRITON_INTERPRET=1 $(PYTHON) examples/00_syntax_cases.py

vector-add:
	$(PYTHON) examples/01_vector_add.py

softmax:
	$(PYTHON) examples/02_fused_softmax.py

matmul:
	$(PYTHON) examples/03_matmul.py

dump:
	PYTHON="$(PYTHON)" ./tools/run_with_dump.sh $(EXAMPLE)

inspect:
	$(PYTHON) tools/inspect_artifacts.py artifacts/dump $(if $(STAGE),--show $(STAGE))

offline-compile:
	$(PYTHON) tools/offline_compile.py

offline-inspect:
	$(PYTHON) tools/inspect_artifacts.py artifacts/offline-dump $(if $(STAGE),--show $(STAGE))

source-tour:
	$(PYTHON) tools/source_tour.py

PYTHON ?= python
.PHONY: test experiment decks macro energy rtl

test:
	$(PYTHON) -m pytest -q
experiment:
	$(PYTHON) -m coracam.experiment
energy:
	$(PYTHON) -m coracam.energy
decks:
	$(PYTHON) -m coracam.spice --generate-only --width 8 16 --seeds 1 --cv 0 --out results/decks
macro:
	$(PYTHON) -m coracam.macro
rtl:
	iverilog -g2012 -s tb -o /tmp/cora_tb rtl/bound_stop.sv rtl/tb_bound_stop.sv
	vvp /tmp/cora_tb

PYTHON ?= python
PDFLATEX ?= pdflatex
BUILD_DIR ?= build
# IEEEtran.cls is the class shipped with the EPFL CS-433 course template.
FIGURES := figures/interpolation.pdf figures/tail-length.pdf

.PHONY: all figures check
all: main.pdf

figures: $(FIGURES)

$(FIGURES) &: plot_figures.py
	$(PYTHON) plot_figures.py

main.pdf: main.tex IEEEtran.cls $(FIGURES)
	mkdir -p $(BUILD_DIR)
	$(PDFLATEX) -halt-on-error -interaction=nonstopmode -output-directory=$(BUILD_DIR) main.tex
	$(PDFLATEX) -halt-on-error -interaction=nonstopmode -output-directory=$(BUILD_DIR) main.tex
	cp $(BUILD_DIR)/main.pdf $@

check: main.pdf
	pdfinfo main.pdf | awk '$$1=="Pages:" { seen=1; if ($$2 > 4) failed=1 } END { exit (!seen || failed) }'

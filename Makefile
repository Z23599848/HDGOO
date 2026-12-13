.PHONY: all paper proofs
all: proofs paper
proofs:
	lake build
paper:
	cd paper && pdflatex -interaction=nonstopmode -halt-on-error HDGOO.tex
	cd paper && pdflatex -interaction=nonstopmode -halt-on-error HDGOO.tex
	! grep -E 'undefined references|Citation .* undefined|Overfull' paper/HDGOO.log

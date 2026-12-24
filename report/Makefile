# Il PDF si compila dai file già presenti nella cartella report.
.PHONY: pdf italiano
pdf:
	latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=build main.tex
	cp build/main.pdf report.pdf

# Opzionale su Debian e Ubuntu, per chi non può installare pacchetti di sistema.
LINGUA := $(CURDIR)/build/italiano
ifneq ($(wildcard build/italiano/pdflatex.fmt),)
export TEXMFHOME := $(LINGUA)/usr/share/texlive/texmf-dist
export TEXFORMATS := $(LINGUA):
endif

italiano:
	bash prepara-italiano.sh

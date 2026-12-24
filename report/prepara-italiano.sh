#!/usr/bin/env bash
# Installa lingua e sillabazione nel solo albero di build, senza sudo.
set -euo pipefail
cd "$(dirname "$0")"
if kpsewhich italian.ldf >/dev/null; then
    echo "Il supporto per l'italiano è già disponibile."
    exit 0
fi
mkdir -p build/italiano
cd build/italiano
if ! compgen -G 'texlive-lang-italian_*.deb' >/dev/null; then
    apt-get download texlive-lang-italian
fi
dpkg-deb -x texlive-lang-italian_*.deb .
export TEXMFHOME="$PWD/usr/share/texlive/texmf-dist"
# Il formato di sistema può essere stato creato senza i pattern italiani.
cp "$(kpsewhich --all language.dat | grep -m1 '^/')" lingua.tmp
if ! grep -q '^italian ' lingua.tmp; then
    printf '\nitalian loadhyph-it.tex\n' >> lingua.tmp
fi
mv lingua.tmp language.dat
pdftex -ini -etex -jobname=pdflatex -progname=pdflatex pdflatex.ini >inizializzazione.log
echo "Formato italiano generato in $PWD."

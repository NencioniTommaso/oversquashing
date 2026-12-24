# Over-squashing e connettività globale in GraphSAGE e GIN su ENZYMES

[Leggi il PDF](report.pdf) · [Sorgente principale](main.tex) · [Bibliografia](riferimenti.bib)

La versione del 24 dicembre 2026 comprende nove pagine di testo, quattro appendici
e la bibliografia. L'analisi di GraphSAGE distingue la replica moderna, la
ricostruzione degli operatori PyG 1.4.2 e gli esperimenti esplorativi senza
test. La sezione [GIN](sezioni/gin.tex) contiene architettura e protocollo.
Le celle dei risultati locali restano vuote fino alla campagna completa.

## Compilare il documento

Bastano i sorgenti, la bibliografia, le figure vettoriali in `figure/` e le righe
delle tabelle in `tabelle/`. Sono tutti inclusi nella cartella. Per compilare
non servono Python, ENZYMES, checkpoint o log. Dalla radice del progetto usa

```bash
make -C report
```

Il comando esegue `latexmk` con pdfLaTeX e Biber, conserva i file intermedi
in `report/build/` e aggiorna `report/report.pdf` solo se la compilazione
riesce. Su Overleaf carica il contenuto della cartella senza `build/` e
seleziona `main.tex` come documento principale, con pdfLaTeX.

Su Debian o Ubuntu con TeX Live, i pacchetti per un'installazione di sistema sono

```bash
sudo apt install make latexmk biber texlive-latex-extra texlive-pictures \
  lmodern texlive-bibtex-extra texlive-lang-italian
```

Se manca solo la lingua italiana e non hai privilegi di amministratore,
puoi preparare il supporto locale con i comandi seguenti. Il primo scarica
il pacchetto della distribuzione con `apt-get download`, lo estrae e costruisce
un formato pdfLaTeX con sillabazione italiana dentro `report/build/italiano/`.
Il secondo rileva automaticamente il formato locale.

```bash
make -C report italiano
make -C report
```

## Origine dei dati e dei testi

| Parte del documento | Fonti di controllo |
| --- | --- |
| Problema, valori pubblicati e architetture | [Alon e Yahav, sezione 4.3, Tabella 2 e Appendice C](https://arxiv.org/abs/2006.05205), [Errica et al., Tabella 3](https://arxiv.org/abs/1912.09893), [GraphSAGE](https://arxiv.org/abs/1706.02216), [GIN](https://arxiv.org/abs/1810.00826) |
| Protocollo e operatori | [Griglia](../configs/benchmark.json), [modelli](../models/), [confronto con il fork](../verify_fa.py), [training](../training.py) |
| Campagne e selezione | `results/graphsage/` e `results/graphsage-pyg142/`, registri `experiments.csv`, log `metrics.csv` e riepiloghi per variante `table2-graphsage-*.json` |
| Diagnosi del fold 3 | `results/gradients/seed-*/`, in particolare `epochs.csv`, `diagnostic.json`, `probe.csv` e `final_probe.csv` |
| Esperimenti appaiati | `results/ablation/`, `results/ablation-fold-7/`, `results/ablation-fold-9/`, con `study.json`, `run.json` ed `epochs.csv` |

Le fonti di studio interne sono `APPUNTI.md`, `PIANO.md` e le note del progetto
05–07 e 11–16. In particolare la nota 12 documenta il confronto tra le due
versioni di PyG, la 13 la diagnosi, le 14–15 le prove appaiate e la 16 la
scomposizione del divario. Le note originali restano nella cartella di studio
Windows. Le fonti pubbliche sono collegate dai titoli in bibliografia.

## Rigenerare figure e tabelle dai log originali

Questo passaggio è facoltativo e usa gli output locali esclusi da Git.
Con la venv Python 3.12 attiva e le dipendenze del progetto installate, dalla radice esegui

```bash
python -m pip install matplotlib==3.10.6
MPLBACKEND=Agg python report/estrai.py
make -C report
```

[estrai.py](estrai.py) ricalcola i vincitori, le medie e la deviazione standard
con divisore 10, confronta i risultati con i JSON e verifica le inizializzazioni
e l'ordine dei batch nelle epoche condivise. Per le curve degli interventi usa
una media mobile retrospettiva di 10 epoche. Le tabelle usano le serie originali.
Il programma sostituisce le tre figure e le sei tabelle derivate dai log.

Il controllo sui quattro riaddestramenti deboli riguarda questa specifica
campagna. Se una nuova esecuzione seleziona candidati diversi o produce altre
traiettorie, bisogna rivedere la diagnosi e aggiornare anche il testo e le
tabelle di sintesi. La semplice compilazione non aggiorna i numeri scritti
nelle sezioni.

## Ripetere gli esperimenti

Questi comandi sono separati dalla compilazione e richiedono un budget di
calcolo. Per l'ambiente, i dati, le prove brevi e le modalità di ripresa
vedi il [README del progetto](../README.md). Dalla radice, con la venv
attiva, i due comandi di campagna su CPU per directory inizialmente vuote sono

```bash
python campaign.py --model graphsage --operators modern --device cpu \
  --threads 1 --workers 12 --output-dir results/graphsage
python campaign.py --model graphsage --variant fa --operators pyg142 --device cpu \
  --threads 1 --workers 12 --output-dir results/graphsage-pyg142
```

Per preparare i tre riepiloghi letti da `estrai.py` usa

```bash
python summarize.py --model graphsage --variant base --output-dir results/graphsage
python summarize.py --model graphsage --variant fa --output-dir results/graphsage
python summarize.py --model graphsage --variant fa --output-dir results/graphsage-pyg142
```

Per il confronto locale con i checkpoint della campagna su Xeon sono state
usate le seguenti opzioni. Su altre CPU la corrispondenza numerica va verificata.
La diagnosi presuppone che il candidato 55 sia stato selezionato sul fold 3.

```bash
export ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 21 22 23
do
  python diagnose_gradients.py --seed "$seed" || break
done
python summarize_gradients.py
for fold in 3 7 9
do
  python ablation.py --fold "$fold" --device cpu --workers 12 || break
  python summarize_ablation.py --fold "$fold" --verify-weights || break
done
```

Il confronto degli interventi fissa il candidato 55 anche sul fold 9, dove
nella campagna storica aveva vinto il 57. Il test è escluso da queste prove.

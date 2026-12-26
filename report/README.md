# Over-squashing e connettività globale in GraphSAGE e GIN su ENZYMES

[Leggi il PDF](report.pdf) · [Sorgente principale](main.tex) · [Bibliografia](riferimenti.bib)

La versione del 26 dicembre 2026 comprende diciassette pagine di testo, dieci appendici
e la bibliografia. L'analisi di GraphSAGE distingue la replica moderna, la
ricostruzione degli operatori PyG 1.4.2 e gli esperimenti esplorativi senza
test. La [sezione 5.4](sezioni/repliche.tex) e l'[appendice F](appendici/repliche.tex)
confrontano tre selezioni di GraphSAGE +FA, a base e seed finali fissi.
La [sezione 5.5](sezioni/seed.tex) spiega quali estrazioni controlla il seed.
La [sezione 5.6](sezioni/incrocio.tex) riporta i nove incroci tra pesi e
ordini del training e la [sezione 6.3](sezioni/tempi.tex) segue la dinamica
dei gradienti e delle attivazioni. Le appendici [G](appendici/seed.tex),
[H](appendici/stati.tex) e [I](appendici/pareggi.tex) documentano il
calcolo delle quote, i pesi salvati e il pareggio nella validation.
La [sezione 7.4](sezioni/adam.tex) e l'[appendice J](appendici/adam.tex)
confrontano i due aggiornamenti del primo momento di Adam e descrivono
un caso in cui il modello recupera dopo un crollo di accuracy.
La sezione [GIN](sezioni/gin.tex) riporta entrambe le campagne GIN con
operatori storici, il confronto con la Tabella 2 e la verifica della dipendenza
dagli archi originali. L'[appendice E](appendici/gin.tex) riporta i risultati
per seed, i controlli sulla selezione e l'effetto del dropout in valutazione.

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
| Campagne e selezione | `results/graphsage/` e `results/graphsage-pyg142/`, registri `experiments.csv`, log `metrics.csv` e riepiloghi moderni per variante e riepilogo storico `table2-graphsage.json` |
| Repliche di GraphSAGE +FA | `results/graphsage-fa-replicas/`, cartelle dei seed 12 e 13, `winners.json`, `folds.csv` e `comparison.json`. Le statistiche derivate sono in `results/analisi-repliche-graphsage/` |
| Inizializzazione e ordine dei batch | [Controllo sul 55](verifica_seed.py), [sampler](../dataset.py), [PyTorch 2.8](https://docs.pytorch.org/docs/2.8/notes/randomness.html) e [Dodge et al.](https://arxiv.org/abs/2002.06305) |
| Incrocio sul fold 9 | `results/graphsage-fa-seed-study/`, [controlli sui file e sui pesi](verifica_incrocio.py) e `results/analisi-incrocio-graphsage/` |
| Adam sul fold 9 | `results/graphsage-adam/`, [studio appaiato](../adam_study.py), [verifica](verifica_adam.py) e `results/analisi-adam/confronto/` |
| GIN | `results/gin-pyg142/`, manifest, registro, riepilogo `table2-gin.json`, checkpoint `best.pt` e log per epoca |
| GIN base, controllo sul pooling | `results/gin-base-sum-pyg142/`, `study.json`, registro dei nove riaddestramenti e riepilogo `gin-base-sum.json` |
| Diagnosi del fold 3 | `results/gradients/seed-*/`, in particolare `epochs.csv`, `diagnostic.json`, `probe.csv` e `final_probe.csv` |
| Esperimenti appaiati | `results/ablation/`, `results/ablation-fold-7/`, `results/ablation-fold-9/`, con `study.json`, `run.json` ed `epochs.csv` |

Le fonti di studio interne sono `APPUNTI.md`, `PIANO.md` e le note del progetto
05–07 e 11–21. In particolare la nota 12 documenta il confronto tra le due
versioni di PyG, la 13 la diagnosi, le 14–15 le prove appaiate e la 16 la
scomposizione del divario. La nota 17 documenta GIN e la 18 il confronto completo di GraphSAGE con gli operatori storici.
La nota 19 riporta le due repliche, la 20 spiega il seed di selezione e il disegno fattoriale e la 21 confronta le implementazioni di Adam. Le note originali restano nella cartella di studio
Windows. Le fonti pubbliche sono collegate dai titoli in bibliografia.

## Rigenerare figure e tabelle dai log originali

Questo passaggio è facoltativo e usa gli output locali esclusi da Git.
Con la venv Python 3.12 attiva e le dipendenze del progetto installate, dalla radice esegui

```bash
python -m pip install matplotlib==3.10.6
ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m report.verifica_repliche
ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m report.verifica_incrocio
ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m report.verifica_adam
MPLBACKEND=Agg python report/estrai.py
make -C report
```

[estrai.py](estrai.py) ricalcola i vincitori, le medie e la deviazione standard
con divisore 10, confronta i risultati con i JSON e verifica le inizializzazioni
e l'ordine dei batch nelle epoche condivise. Per le curve degli interventi usa
una media mobile retrospettiva di 10 epoche. Le tabelle usano le serie originali.
Il programma sostituisce le otto figure e le diciassette tabelle derivate dai log.

Il controllo sui quattro riaddestramenti deboli riguarda questa specifica
campagna. Se una nuova esecuzione seleziona candidati diversi o produce altre
traiettorie, bisogna rivedere la diagnosi e aggiornare anche il testo e le
tabelle di sintesi. La semplice compilazione non aggiorna i numeri scritti
nelle sezioni.

## Verificare i checkpoint GraphSAGE

Dalla radice, con la campagna storica completa e i dati disponibili, esegui

```bash
ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m report.verifica_graphsage
```

[verifica_graphsage.py](verifica_graphsage.py) controlla i 1.500 run, ricostruisce i
vincitori e il riepilogo, rilegge i pesi e verifica le metriche dei checkpoint
selezionati. Ricostruisce le permutazioni dei loader al fine di riprodurre le
medie per batch. L'identità numerica è stata verificata sulle due CPU descritte
nell'appendice D. Potrebbe dipendere dalle librerie e dall'hardware.

Nel file locale `report/build/verifica-graphsage.csv` ogni riga contiene il fold,
il seed, l'indice del grafo, l'etichetta e le predizioni di base e +FA ottenute
nella stessa valutazione di verifica. I dati della campagna restano invariati.
Lo script confronta inoltre il diametro di ciascun grafo del test con il numero
di strati selezionato dalla base e conta separatamente i grafi disconnessi.
I controlli non richiedono riaddestramenti.

## Verificare le repliche di GraphSAGE FA

Con ENZYMES, gli split, la campagna storica, le repliche e i controlli
`original` delle ablation sui fold 3, 7 e 9, esegui dalla radice

```bash
ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m report.verifica_repliche
```

[verifica_repliche.py](verifica_repliche.py) controlla manifest, griglie,
indici, metriche, pesi e provenienza dei finali. Ricalcola le metriche dei
30 vincitori +FA sulla validation e dei 105 riaddestramenti distinti di base
e +FA su validation e test. Confronta anche i nove controlli del 55 con i
training corrispondenti e misura gli ingressi nulli dell'ultimo strato lineare
sui 486 grafi di training di ogni checkpoint finale +FA. La verifica esatta
usa le opzioni CPU descritte nell'appendice D e può dipendere dall'hardware.

Il comando salva quattro CSV in `results/analisi-repliche-graphsage/`.

| File | Unità di analisi |
| --- | --- |
| `selezioni.csv` | 2.160 training di selezione +FA, 72 candidati × 10 fold × 3 seed |
| `finali-distinti.csv` | 75 riaddestramenti +FA, una volta per ogni combinazione di fold, candidato e seed finale |
| `confronto.csv` | 90 righe di confronto con la base. Il campo `owner` identifica la campagna che ha prodotto il checkpoint |
| `fold.csv` | 30 righe, una per selezione e fold. La colonna `other_pct` usa il medesimo candidato negli altri due seed di selezione sullo stesso fold |

La base è sempre quella del seed 11. Il confronto delle tre serie serve a
misurare la sensibilità della selezione di +FA. Gli altri due seed vedono gli
stessi grafi di validation. Gli score ottenuti su questi grafi non forniscono
una stima indipendente della generalizzazione.

## Separare pesi iniziali e ordine dei batch

Dalla radice del progetto, con le dipendenze installate, `data/ENZYMES.zip`
e `data/splits/ENZYMES_splits.json`, esegui

```bash
ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m report.verifica_seed
```

Il controllo CPU ricostruisce i primi due ordini di training del candidato
55 di GraphSAGE +FA `pyg142` sul fold 9 per i seed 11, 12 e 13. Verifica
anche gli esempi sui candidati 49 e 57 e sul passaggio di validation.
Esegue solo due epoche per ciascuna delle nove combinazioni. Il CSV
`report/build/seed.csv` contiene gli identificativi, le impronte SHA-256
dei parametri iniziali e degli ordini di training e validation, loss e
accuracy per epoca. Non si carica alcun checkpoint e non si valuta il test.

Con i tre archivi di selezione locali aggiungi `--confronta-log`. Per le
tre combinazioni originali ripete anche la validation nell'ordine storico
e richiede l'uguaglianza esatta di 24 valori dei `metrics.csv`. Le metriche
salvate nel nuovo CSV usano sempre la sequenza di validation comune.
Altre librerie numeriche o CPU possono produrre differenze. La tabella in
appendice G usa `train_loss` per `epoch=2`, con `init` sulle righe e `order`
sulle colonne. Lo [studio completo](../seed_study.py) usa le stesse funzioni
per preparare e leggere i batch, con i [comandi della campagna](../README.md#campagna-completa-per-separare-i-due-fattori).

## Verificare le nove traiettorie del fold 9

Servono la directory completa `results/graphsage-fa-seed-study/`, i tre
run originali di selezione del 55 nel fold 9 (in `results/graphsage-pyg142/`
e `results/graphsage-fa-replicas/seed-12/` e `seed-13/`), i dati e gli split.
Il comando si esegue dalla radice con la venv attiva.

```bash
ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m report.verifica_incrocio
```

[verifica_incrocio.py](verifica_incrocio.py) rigenera i controlli, confronta
gli hash, ricostruisce le statistiche dai 92.352 batch e ricalcola i
riepiloghi in una directory temporanea. Rivaluta su training e validation
i nove checkpoint scelti e i nove stati finali. Ripete un passo di Adam
per cella su una copia per confrontare la direzione degli aggiornamenti.
La verifica richiede l'identità numerica con i valori archiviati. Su hardware
diverso si possono avere scarti anche con le stesse versioni delle librerie.
Gli archivi ricevuti da logos restano invariati. Il test è escluso.

I CSV prodotti in `results/analisi-incrocio-graphsage/` sono

| File | Contenuto |
| --- | --- |
| `celle.csv` | Esiti, tempi di comparsa di vettori nulli e misure a pesi fissi |
| `epoche.csv` | 5.772 epoche con componenti attive per grafo, gradienti, aggiornamenti e sonda fissa |
| `quote.csv` | Quote descrittive della somma dei quadrati per i due esiti |
| `primo-passo.csv` | Coseni fra gradienti e fra aggiornamenti di Adam a parità di pesi iniziali |
| `ordini-validation.csv` | Verifica del pareggio con i due checkpoint delle epoche 460 e 591 |

Per rigenerare solo la figura e le cinque tabelle dell'incrocio usa
`MPLBACKEND=Agg python -c "from report.estrai import crossed_seeds; crossed_seeds()"`,
poi `make -C report`.

## Verificare il confronto dei due aggiornamenti di Adam

Il controllo leggero `python adam_study.py --verify` richiede solo
`results/graphsage-adam/` oltre al codice e alle dipendenze del progetto.
Per riprodurre la sezione 7.4 e l'appendice J dai log servono anche
`results/graphsage-fa-seed-study/`, lo ZIP di ENZYMES e gli split.

```bash
ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m report.verifica_adam
MPLBACKEND=Agg python -c "from report.estrai import adam_comparison; adam_comparison()"
make -C report
```

[verifica_adam.py](verifica_adam.py) confronta controlli e log con la
campagna precedente e ricostruisce i primi due passi di ogni coppia.
Verifica le statistiche per batch ed epoca, rivaluta su training e
validation i pesi scelti e finali dei 36 modelli e ripercorre la base
storica con pesi e ordine 12 fino all'ultima eccezione osservata.
Le uguaglianze numeriche esatte sono state verificate sulla CPU locale.
I log originali rimangono in sola lettura. I risultati dell'analisi sono
in `results/analisi-adam/confronto/`.

| File | Contenuto |
| --- | --- |
| `training.csv` | 36 traiettorie, controlli a pesi fissi, risposte corrette in validation con orizzonte comune e completo, batch senza segnale |
| `coppie.csv` | 18 differenze storico meno moderno, distanze relative tra pesi e medie ricostruite escludendo una coppia alla volta |
| `saturazione.csv` | 26 batch della base, margine del grafo attivo e derivate della loss sui logit in float32 e float64 |

Le colonne `delta_val_hits_common` e `delta_val_hits` contano le differenze
di risposte corrette sui 54 grafi. Per ottenere l'interazione in punti
percentuali, sottrarre la somma delle nove differenze base da quella delle
nove differenze +FA, poi moltiplicare per `100/(9*54)`.

## Verificare i checkpoint GIN

Con i dati e l'intera campagna disponibili, esegui dalla radice della repo

```bash
ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m report.verifica_gin
```

[verifica_gin.py](verifica_gin.py) ricalcola il riepilogo in memoria, controlla
gli hash e ricostruisce le permutazioni e le maschere di dropout fino all'epoca
selezionata. Verifica esattamente loss e accuracy dei 20 vincitori e dei 60
riaddestramenti su validation e dei 60 riaddestramenti su test. Il confronto
esatto è stato verificato su Intel Core i9-13900H con le versioni del progetto.
Su altri sistemi le librerie numeriche possono dare risultati diversi.

Solo su validation il programma calcola l'accuracy attesa sulle maschere della
testa iniziale e conta i grafi per cui cambia almeno un logit rimuovendo gli
archi originali a parità di maschera. Scrive `report/build/verifica-gin.csv`.
I log e i checkpoint della campagna restano invariati.

Per i nove riaddestramenti della base con griglia ristretta alla somma, aggiungi
`--sum-only` al comando di verifica. La verifica confronta ogni checkpoint con
il log della propria epoca, ricostruisce le maschere originali e salva i controlli
in `report/build/verifica-gin-sum.csv`. Il programma `estrai.py` ricostruisce
le dieci medie dai registri delle due campagne, verificando il riuso dei seed
e il riepilogo. Nella tabella del controllo compaiono solo i fold cambiati.

## Ripetere gli esperimenti

Questi comandi sono separati dalla compilazione e richiedono un budget di
calcolo. Per l'ambiente, i dati, le prove brevi e le modalità di ripresa
vedi il [README del progetto](../README.md). Dalla radice, con la venv
attiva, i comandi di campagna su CPU per directory inizialmente vuote sono

```bash
python campaign.py --model graphsage --operators modern --device cpu \
  --threads 1 --workers 12 --output-dir results/graphsage
python campaign.py --model graphsage --variant fa --operators pyg142 --device cpu \
  --threads 1 --workers 12 --output-dir results/graphsage-pyg142
python campaign.py --model graphsage --variant base --operators pyg142 --device cpu \
  --threads 1 --workers 24 --output-dir results/graphsage-pyg142 --resume
python replicate_graphsage.py --device cpu --workers 24 --threads 1
python campaign.py --model gin --operators pyg142 --device cpu \
  --threads 1 --workers 24 --output-dir results/gin-pyg142
```

Per preparare i quattro riepiloghi letti da `estrai.py` usa

```bash
python summarize.py --model graphsage --variant base --output-dir results/graphsage
python summarize.py --model graphsage --variant fa --output-dir results/graphsage
python summarize.py --model graphsage --output-dir results/graphsage-pyg142
python summarize.py --model gin --output-dir results/gin-pyg142
```

Dopo la campagna GIN, il [controllo della griglia ristretta](../gin_sum.py)
riusa i risultati compatibili e calcola i soli training mancanti.

```bash
export ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python gin_sum.py --workers 9
python -m report.verifica_gin --sum-only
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

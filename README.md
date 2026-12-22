# OverSquashing

Riproduzione parziale della Tabella 2 di [Alon e Yahav](https://arxiv.org/abs/2006.05205)
con GIN e GraphSAGE, ciascuna nella versione base e con ultimo layer fully adjacent (+FA).

**Stato.** Sono disponibili GIN e GraphSAGE base e +FA, il caricamento di ENZYMES e i controlli
dei dieci fold. Per completare i moduli segui [il piano di implementazione](IMPLEMENTAZIONE.md).
Sono disponibili training, validation, early stopping, checkpoint e [registro dei run](#registro-degli-esperimenti) su ENZYMES. Il riepilogo statistico tra fold è ancora da implementare.

## Percorso di studio con i notebook

I notebook includono gli output. Per eseguirli in VS Code su WSL prepara la
`.venv`, installa le dipendenze del progetto e scarica ZIP e split come descritto
sotto. Dalla radice del progetto con la venv attiva, installa le sole dipendenze
aggiuntive per i notebook.

```bash
python -m pip install -r requirements-notebooks.txt
python -m pip check
```

Con le estensioni Python e Jupyter seleziona il kernel `.venv/bin/python`.
Ogni notebook parte da zero e usa i file locali. Esegui le celle dall'alto
verso il basso con Shift+Invio. Le prime tre tappe seguono lo stesso grafo TU 34.

| Tappa | Domanda guida |
| --- | --- |
| [01 · I file di ENZYMES](notebooks/01_files_ENZYMES.ipynb) | Come si collegano le righe dei cinque file? |
| [02 · Grafo e tensori](notebooks/02_grafo_e_tensori.ipynb) | Come diventa il nodo 1109 il nodo 0? Come leggo il disegno e la matrice? |
| [03 · Batch e FA](notebooks/03_batch_e_FA.ipynb) | Come si tengono separati i grafi e quanti messaggi si aggiungono? |
| [04 · GIN e GraphSAGE](notebooks/04_GIN_e_GraphSAGE.ipynb) | Come diventano 14 nodi due predizioni di sei logits? |
| [05 · Training e checkpoint](notebooks/05_training_e_checkpoint.ipynb) | Quando cambiano i pesi e come si recupera l'epoca migliore? |

Il quinto notebook esegue un esempio didattico su CPU con due grafi di training
e due di validation. Usa file temporanei ed esclude il test. Le metriche
dell'esercizio non sono risultati della campagna sperimentale.

## Ambiente e test

Da Ubuntu WSL, nella cartella del progetto, con Python 3.12.3.
Crea l'ambiente solo al primo utilizzo.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

In VS Code seleziona
`.venv/bin/python` come interprete.

## Dipendenze

Installazione CPU con Python 3.12.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torch_geometric, numpy; print(torch.__version__, torch_geometric.__version__, numpy.__version__)"
```

Per CUDA sostituisci il primo comando con quello per la build compatibile di
[PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/).
Il file requirements.txt fissa le dipendenze dirette. Prima degli esperimenti
registra anche le versioni effettive con `python -m pip freeze` nei risultati.

Verifica preliminare già eseguita con uv nell'ambiente virtuale, senza installazione.

```bash
uv pip install --dry-run --no-cache -r requirements.txt 'torch==2.8.0+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
```

## Dati e riferimenti

- [TUDataset](https://chrsmrrs.github.io/datasets/docs/datasets/) per ENZYMES e NCI1.
- [Split di Errica et al.](https://github.com/diningphil/gnn-comparison/tree/master/data_splits/CHEMICAL) e [implementazione del benchmark](https://github.com/tech-srl/bottleneck/tree/main/gnn-comparison).
- Articoli di [GIN](https://arxiv.org/abs/1810.00826) e [GraphSAGE](https://arxiv.org/abs/1706.02216).

Conserva i dati locali in `data/` e gli output in `results/`. Entrambe le directory
sono ignorate da Git. Conserva invece le configurazioni riproducibili in `configs/`.

### Scaricare ENZYMES dalla radice del progetto

Il [loader di Errica](https://github.com/diningphil/gnn-comparison/blob/c524e97193e31195370efc2c3c344dd1d8f5c460/datasets/manager.py) scarica i grafi da TUDataset. Per replicare gli split usiamo il JSON della stessa revisione.

```bash
mkdir -p data/splits
curl -fsSL https://www.chrsmrrs.com/graphkerneldatasets/ENZYMES.zip -o data/ENZYMES.zip
curl -fsSL https://raw.githubusercontent.com/diningphil/gnn-comparison/c524e97193e31195370efc2c3c344dd1d8f5c460/data_splits/CHEMICAL/ENZYMES_splits.json -o data/splits/ENZYMES_splits.json
python3 -m zipfile -t data/ENZYMES.zip
sha256sum data/ENZYMES.zip data/splits/ENZYMES_splits.json
```

SHA-256 osservati, nello stesso ordine.

```text
13d832eb6ffa084192daf6e5750250028a18437ee692c38d29a10cd60e18aaf4
105daf1c521fbbb05c1500fba13446d74d7d2a85d385b8e4b1f08b4b4e00541a
```

### Verificare il caricamento

Con le dipendenze installate e i due file scaricati, dalla radice esegui

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
python dataset.py
```

Il test di integrazione confronta ciascun grafo PyG con i file TU nell'ordine
originale. Senza ZIP viene saltato. Prima di procedere controlla che non vi siano
test saltati. Lo script stampa il primo grafo, le dimensioni del primo fold
e un batch di training con seed 11. Nessun addestramento viene avviato.

Per seguire il [preprocessing di Errica](https://github.com/diningphil/gnn-comparison/blob/c524e97193e31195370efc2c3c344dd1d8f5c460/datasets/graph.py)
usiamo tutte le 21 colonne, disponendo prima il tipo di nodo one-hot e poi i
18 attributi. Gli indici del JSON si riferiscono ai grafi in ordine di file.

## Provare i classificatori su un batch

Con ambiente attivo e dati preparati, eseguire dalla radice. I valori predefiniti
dei costruttori corrispondono alle architetture del pilot. Questo esempio non legge
automaticamente il JSON e non avvia il training.

```bash
OMP_NUM_THREADS=1 python - <<'PY'
import torch
from dataset import load_enzymes, load_splits, make_loaders
from models import GIN, GraphSAGE

graphs = load_enzymes()
split = load_splits(len(graphs))[0]
torch.manual_seed(11)
train, _, _ = make_loaders(graphs, split, batch_size=32)
batch = next(iter(train))

for architecture in (GIN, GraphSAGE):
    for use_fa in (False, True):
        torch.manual_seed(11)
        model = architecture(input_dim=21, hidden_dim=32, output_dim=6, use_fa=use_fa)
        model.eval()
        with torch.no_grad():
            logits = model(batch)
        print(architecture.__name__, use_fa, logits.shape, sum(p.numel() for p in model.parameters()))
PY
```

| Modello | Livelli di propagazione | Lettura del grafo | Parametri base e +FA |
| --- | ---: | --- | ---: |
| [GIN](models/gin.py) | 4 | Somma di 5 contributi alla classificazione | 11.838 |
| [GraphSAGE](models/graphsage.py) | 3 | Concatenazione, massimo globale e due Linear | 8.838 |

Tutte le varianti restituiscono logits [32, 6]. [FA](models/fa.py) sostituisce
solo gli archi dell'ultima convoluzione con le coppie ordinate interne a ogni grafo,
diagonale inclusa. La maschera temporanea ha dimensione quadratica rispetto al numero
totale di nodi nel batch. Per un batch PyG su CUDA spostare modello e batch sullo
stesso dispositivo prima del forward.

Seguiamo il [fork di Alon e Yahav](https://github.com/tech-srl/bottleneck/tree/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/models/graph_classifiers)
e i [classificatori di Errica et al.](https://github.com/diningphil/gnn-comparison/tree/c524e97193e31195370efc2c3c344dd1d8f5c460/models/graph_classifiers).
GIN proietta prima del pooling al livello zero e dopo ai livelli successivi.
Disattiviamo tutto il dropout in eval, anche al livello zero dove il fork lo lascia
attivo per p > 0. GraphSAGE usa tutti i vicini e riceve l'aggregazione direttamente
nel costruttore di SAGEConv per compatibilità con PyG 2.7.0. Il pilot usa mean.

## Training e validation su ENZYMES

Dopo aver preparato ambiente e dati, dalla radice con la venv attiva, eseguire il
pilot su CPU. Il comando usa [configs/pilot.json](configs/pilot.json) e allena
separatamente GIN e GraphSAGE, ciascuna base e +FA, per 3 epoche sul fold 0.

```bash
python train.py --device cpu
```

Per una sola combinazione o per vedere tutte le opzioni

```bash
python train.py --model gin --variant fa --device auto --fold 0 --epochs 3 --seed 11
python train.py --help
```

Gli argomenti da terminale hanno precedenza sul JSON. Puoi cambiare anche
`--config`, `--batch-size`, `--patience`, `--threads` e `--output-dir`.
Il dataset supportato è ENZYMES, i fold vanno da 0 a 9. Il valore predefinito
`auto` usa CUDA se disponibile, altrimenti CPU. Con `--device cuda` e CUDA
indisponibile il programma si ferma prima del caricamento dei dati.

[train.py](train.py) crea il modello e Adam. [training.py](training.py) esegue le
epoche, valuta sui 54 grafi di validation e ripristina il modello con validation
loss minima. A parità sceglie l'epoca più recente. Il pilot usa patience 500,
quindi termina per il limite di 3 epoche. Il test set resta fuori da fit.

Il pilot mescola i grafi separatamente in train, validation e test, come nel
[codice di Alon e Yahav](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/experiments/EndToEndExperiment.py#L71-L82)
con il [loader di Errica](https://github.com/diningphil/gnn-comparison/blob/c524e97193e31195370efc2c3c344dd1d8f5c460/datasets/manager.py#L182-L227).
Lo shuffle lascia invariata l'appartenenza ai tre insiemi. Il training è sempre
mescolato. Il campo `shuffle_eval` in `config.json` registra la scelta per
validation e test. I vecchi JSON privi del campo mantengono l'ordine fisso in
valutazione, salvo override con `--shuffle-eval`.

Per un confronto futuro, ripetere a parità di fold, seed e iperparametri
con l'ordine fisso del primo pilot in validation e test.

```bash
python train.py --device cpu --no-shuffle-eval --output-dir results/pilot-fixed-eval
```

Confrontare le curve di validation e l'epoca selezionata. La validation
mescolata può cambiare lo stato del generatore casuale condiviso con il
training e quindi i batch delle epoche successive.

Ogni esecuzione stampa la propria directory sotto
`results/pilot/ENZYMES/<modello>/<variante>/fold-<n>/seed-<s>/<timestamp>/`.

| File | Contenuto |
| --- | --- |
| experiment.log | Eventi con data, ora, livello, diagnostica del primo batch ed eventuali traceback |
| config.json | Parametri effettivi, seed, device, ambiente e SHA-256 degli split |
| environment.json | CPU, RAM visibile, eventuale GPU e VRAM, versioni, commit Git e modifiche locali |
| metrics.csv | Learning rate, loss e accuracy per epoca, secondi di training e validation |
| best.pt | Modello, Adam, eventuale StepLR, epoca e metriche di validation scelte |
| summary.json | Stato, orari, durata totale, picco di memoria e, al successo, epoche e metriche del checkpoint scelto |

Le accuracy nei file sono frazioni tra 0 e 1. La RAM è il picco cumulativo del
processo Linux. Su CUDA si registra anche il picco di memoria allocata da PyTorch
per la singola esecuzione. Il checkpoint contiene lo stato migliore per valutare
il modello. Non è prevista la ripresa automatica dall'ultima epoca.

### Registro degli esperimenti

Per una prova su CPU con una sola variante puoi eseguire

```bash
python train.py --device cpu --model gin --variant base --epochs 1 --output-dir results/prova
```

Il primo messaggio `RUNNING` indica la cartella del run. Il terminale mostra
configurazione essenziale, numero di parametri, metriche per epoca, cambi di
learning rate, salvataggi, eventuale early stopping ed esito. Il file
`experiment.log` aggiunge i messaggi `DEBUG` con configurazione completa,
modello e forme dei tensori del primo batch di training e validation di ogni
epoca. Per seguirlo da un altro terminale usa `tail -f <cartella_del_run>/experiment.log`.

All'avvio e alla chiusura di ogni run il programma aggiorna **`experiments.csv`**
nella cartella scelta con `--output-dir` (di default `results/pilot`). Ogni riga
identifica un run tramite il percorso relativo `run_dir`. Due ripetizioni con
lo stesso seed restano distinte. Per i run sotto `results/` il programma aggiorna
anche **`results/experiments.csv`** con tutte le campagne e i vecchi pilot.
Per rigenerare l'indice dopo aver spostato o importato risultati e leggerlo, esegui

```bash
python experiment_log.py results
python - <<'PY'
import csv
with open("results/experiments.csv", newline="") as file:
    for row in csv.DictReader(file):
        print(row["status"], row["run_dir"], row["best_epoch"], row["val_acc"])
PY
```

Per output esterni a `results/` viene aggiornato solo l'indice locale.
Sono indicizzate le directory con
`summary.json` nella struttura del progetto. Il comando riscrive il CSV
senza modificare i file dei singoli run. Conserva eventuali note personali
in un altro file. I campi assenti nei vecchi pilot restano vuoti.

| Stato | Come interpretarlo |
| --- | --- |
| `RUNNING` | Avvio registrato. Dopo un arresto forzato o un blackout può restare così. Verifica il processo e l'ultima epoca salvata. |
| `COMPLETED` | Checkpoint ripristinato, anche in caso di early stopping. |
| `FAILED` | Eccezione durante il run. Leggi `error` e il traceback nel log. |
| `INTERRUPTED` | Ctrl+C gestito. Le epoche già scritte e l'ultimo checkpoint completato restano disponibili. |
| `UNREADABLE` | Il registro non ha potuto leggere un riepilogo. Verifica i JSON della cartella indicata. |

Un errore o Ctrl+C interrompe il comando. Un run interrotto prima della prima
epoca può avere solo parte dei file. Gli errori di sintassi della CLI precedono
l'apertura del registro. Per ripetere una prova usa
`python train.py --config <cartella_del_run>/config.json`. Si crea una nuova
cartella. Con `git_dirty=true` il commit da solo non ricostruisce le modifiche
locali. Se Git è assente, i campi non disponibili valgono `null`.

`metrics.csv` misura training e validation di ogni epoca. `total_seconds` include
anche la preparazione del run e i checkpoint. Solo il primo run del processo
carica i grafi. Su Linux/WSL la RAM totale è quella visibile al sistema Linux.
Il registro usa la libreria standard Python, incluso `fcntl` per coordinare le
scritture tra processi su Linux/WSL. Log, checkpoint e dati sotto `results/`
restano esclusi da Git e dalla consegna.

### Ricaricare un checkpoint e controllare la validation

Con la stessa versione dei dati, specifica il percorso di una directory stampata
da train.py. L'esempio ricalcola le metriche su CPU anche per pesi salvati su GPU.

```python
import json
from pathlib import Path
import torch

from dataset import load_enzymes, load_splits, make_loaders
from train import build_model
from training import evaluate, load_checkpoint

run_dir = Path(input("Directory del run: "))
config = json.loads((run_dir / "config.json").read_text())
name, = config["models"]
variant, = config["variants"]
device = torch.device("cpu")
torch.set_num_threads(config["threads"])
model, _, _ = build_model(name, variant, config["models"][name], device)
best = load_checkpoint(model, run_dir / "best.pt", device)

graphs = load_enzymes()
split = load_splits(len(graphs))[config["fold"]]
_, validation, _ = make_loaders(
    graphs, split, config["batch_size"], shuffle_eval=config.get("shuffle_eval", False)
)
print("Checkpoint", best["epoch"], best["val_loss"], best["val_acc"])
print("Validation", evaluate(model, validation, device))
```

Con validation mescolata, ricaricare il checkpoint può raggruppare i grafi
in batch diversi. Sono possibili piccoli scarti di arrotondamento nella loss.

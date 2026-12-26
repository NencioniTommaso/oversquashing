# OverSquashing

Riproduzione parziale della Tabella 2 di [Alon e Yahav](https://arxiv.org/abs/2006.05205)
con GIN e GraphSAGE, ciascuna nella versione base e con ultimo layer fully adjacent (+FA).

Il report [Over-squashing e connettività globale in GraphSAGE e GIN su ENZYMES](report/report.pdf)
documenta la riproduzione di GraphSAGE, la diagnosi dei gradienti e gli esperimenti
sui fold 3, 7 e 9. Con gli operatori storici la base GraphSAGE ottiene 57,56 ± 7,72%
e +FA 56,94 ± 9,06%. Le sezioni 4 e 5 e l'appendice A riportano il confronto per fold
e seed e le [verifiche sui checkpoint](report/README.md#verificare-i-checkpoint-graphsage).
La sezione 5.4 e l'appendice F esaminano due ulteriori selezioni di GraphSAGE
+FA. Mantenendo fissa la base, la differenza di test passa da −0,61 punti
(seed 11) a +1,89 (seed 12) e −5,06 (seed 13).
Per GIN con operatori storici abbiamo ottenuto 66,94 ± 4,78% per la base
e 68,22 ± 6,41% per +FA. La sezione 8 e l'appendice E discutono selezione, dropout e
dipendenza dagli archi. I [sorgenti LaTeX e le
istruzioni di compilazione](report/README.md) sono nella cartella `report/`.

**Stato.** Sono disponibili GIN e GraphSAGE base e +FA su ENZYMES e
[NCI1](#esperimenti-su-nci1), con controlli dei dieci fold. Vedi anche
[il piano di implementazione](IMPLEMENTAZIONE.md).
Per la [campagna ENZYMES](#campagna-enzymes) usa `campaign.py`. Per una prova
breve su un fold usa `train.py`. Entrambi scrivono nel [registro dei run](#registro-degli-esperimenti).

Per selezionare la [semantica degli operatori](#operatori-pyg-142) usa
`--operators pyg142`. Il valore predefinito è `modern` per ENZYMES e `pyg142` per NCI1.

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

## Esperimenti su NCI1

Vedi [piano, protocollo e verifiche](NCI1.md). Stesso formato TU di
ENZYMES. In NCI1 i nodi hanno solo il tipo one-hot di 37 componenti e
la rete produce due logit. I dieci fold hanno da 410 a 412 grafi di test.
Gli indici del JSON si riferiscono ai grafi in ordine originale.
La campagna NCI1 usa `pyg142` come impostazione predefinita e Adam di
PyTorch 2.8 come nel confronto principale su ENZYMES.

### Preparazione e controlli locali

Dalla radice della repo con la venv attiva, scarica i due file se mancano.
I comandi usano lo [ZIP di TUDataset](https://chrsmrrs.github.io/datasets/docs/datasets/)
e gli [split pubblicati da Errica](https://github.com/diningphil/gnn-comparison/blob/c524e97193e31195370efc2c3c344dd1d8f5c460/data_splits/CHEMICAL/NCI1_splits.json).
Non servono i file ENZYMES per addestrare su NCI1.

```bash
mkdir -p data/splits
curl -fsSL https://www.chrsmrrs.com/graphkerneldatasets/NCI1.zip -o data/NCI1.zip
curl -fsSL https://raw.githubusercontent.com/diningphil/gnn-comparison/c524e97193e31195370efc2c3c344dd1d8f5c460/data_splits/CHEMICAL/NCI1_splits.json -o data/splits/NCI1_splits.json
python dataset.py --dataset NCI1
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_nci1.py -v
```

Il primo comando Python controlla le impronte di [configs/nci1.json](configs/nci1.json)
e legge tutti i grafi e gli split. Per verificare la pipeline, il pilot
seguente allena i quattro modelli per due epoche sul fold 3 senza test.
La directory predefinita è `results/pilot-nci1-pyg142/`. Il pilot usa
la configurazione didattica di `configs/pilot.json`. Per misurare il
costo di candidati della griglia usa il benchmark successivo.

```bash
python train.py --dataset NCI1 --operators pyg142 --device cpu --fold 3 --epochs 2
python campaign.py --dataset NCI1 --operators pyg142 --dry-run
```

### Misurare il parallelismo sulla CPU di destinazione

I due benchmark usano il fold 0, solo training e validation. I 48
candidati sono bilanciati per larghezza, profondità e aggregazione in
GraphSAGE, per larghezza, profondità e batch in GIN. Ogni prova usa gli
stessi candidati per confrontare i worker. Ogni modello ha la sua classifica.

```bash
for model in graphsage gin; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -u benchmark_parallel.py --dataset NCI1 --model "$model" --operators pyg142 \
    --variant both --workers 12 16 24 --threads 1 --candidates 48 --epochs 3 --repeats 3 \
    --output-dir "benchmarks/nci1/$model" || break
done
```

I tre giri ruotano l'ordine dei worker. La classifica confronta le mediane
dei tempi di base e +FA sommati per prova. Il benchmark conserva i log,
le metriche e i checkpoint. Il coordinatore rigenera il solo `experiments.csv`
locale una volta a fine prova, fuori dal tempo misurato, anche in caso di
Ctrl+C. Così i worker evitano di attendere il lock del registro e il tempo
misurato è indipendente dalle scansioni dell'archivio. Nelle campagne il
coordinatore aggiorna periodicamente il registro locale e quello globale.

Ogni prova crea una cartella con timestamp. Leggi `ranking.json` per tempi
e picco RAM per processo. Per riprendere ripeti il comando del singolo
modello con le stesse opzioni e `--resume percorso/della/prova`. Il
benchmark scarta le misure incomplete e confronta metriche e checkpoint
a tolleranza zero. Dopo il cambio di gestione del registro occorre una
nuova prova per evitare di mescolare misure ottenute con costi diversi.

### Campagna, stato, ripresa e risultati

L'esempio usa i 24 processi scelti per logos. Su altre macchine scegli il
numero di processi con il benchmark. Sostituisci `graphsage` con `gin` per
l'altra campagna. Le varianti base e +FA sono entrambe incluse.

```bash
model=graphsage
workers=24
out="results/nci1/${model}-pyg142"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u campaign.py --dataset NCI1 --model "$model" --operators pyg142 \
  --device cpu --workers "$workers" --threads 1 --output-dir "$out"
```

Nella shell in cui usi i comandi successivi imposta le stesse tre variabili.

```bash
python campaign.py --dataset NCI1 --model "$model" --workers "$workers" --output-dir "$out" --status
```

Dopo un'interruzione riparti con

```bash
python -u campaign.py --dataset NCI1 --model "$model" --operators pyg142 \
  --device cpu --workers "$workers" --threads 1 --output-dir "$out" --resume
```

I training già completati vengono verificati e saltati. Quelli interrotti
ripartono dal seed iniziale. Il registro è `experiments.csv`, i singoli run
sono in `NCI1/<modello>/<variante>/fold-*/seed-*/` sotto `$out`.
Il conteggio atteso è 1.500 per GraphSAGE e 2.620 per GIN. A campagna
conclusa, anche sulla copia locale, usa

```bash
python summarize.py --dataset NCI1 --model "$model" --output-dir "$out"
```

Ottieni `table2-<modello>.json` e `table2-<modello>-folds.csv`. Omettendo
`--output-dir` in tutti i comandi NCI1 con `pyg142`, la cartella comune
diventa `results/nci1-pyg142/`. Per aggiungervi il secondo modello usa
`--resume`. Il flag `--dataset` in lettura controlla il dataset salvato.
Per la procedura di selezione e gli artefatti valgono anche le istruzioni
della [campagna ENZYMES](#campagna-enzymes).

## Preparare ENZYMES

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
Nel pilot disattiviamo il dropout in eval. Nella campagna resta attivo al
livello zero per p > 0 come nel fork. GraphSAGE usa tutti i vicini e riceve l'aggregazione direttamente
nel costruttore di SAGEConv per compatibilità con PyG 2.7.0. Il pilot usa mean.

### Verifica FA contro il codice pubblicato

[GraphSAGE](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/models/graph_classifiers/GraphSAGE.py#L45-L53)
e [GIN](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/models/graph_classifiers/GIN.py#L65-L70)
usano `last_layer_fa`. Per +FA va impostato esplicitamente a vero, perché
i due YAML pubblicati contengono `false`. L'uguaglianza tra gli ID dei grafi
è simmetrica. Perciò scambiare i due assi del confronto in [fa.py](models/fa.py)
lascia invariata la maschera. Per un grafo di n nodi si ottengono n² archi.
La conversione a interi nel fork serve a ricavare anche valori che poi scarta.

Verifica facoltativa su CPU con le versioni del progetto. Dalla radice del
repository, con la venv attiva, scarica i due file in una directory temporanea.
[verify_fa.py](verify_fa.py) ne controlla gli SHA-256 prima di eseguirli.
Omette solo l'import inutilizzato di SelfAttention in GIN.

```bash
ref_dir=$(mktemp -d)
url=https://raw.githubusercontent.com/tech-srl/bottleneck/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/models/graph_classifiers
curl -fsSL "$url/GIN.py" -o "$ref_dir/GIN.py"
curl -fsSL "$url/GraphSAGE.py" -o "$ref_dir/GraphSAGE.py"
python verify_fa.py "$ref_dir"
# Facoltativo, se sono disponibili i dati e l'intera campagna con i checkpoint
python verify_fa.py "$ref_dir" --campaign results/graphsage
```

Il primo comando Python prova le 400 combinazioni di candidato e variante su
tre grafi sintetici, in train ed eval, con inizializzazione e dropout abbinati.
Confronta archi per layer, logits, stato dei moduli e gradienti su input e pesi
a tolleranza zero. Non riaddestra i modelli. Il secondo ripete la prova e
controlla anche gli archi sui 600 grafi ENZYMES, i file della campagna e
i 60 checkpoint finali di GraphSAGE sul rispettivo fold di test.

**Limiti del confronto.** In [PyG 1.4.2](https://github.com/pyg-team/pytorch_geometric/blob/1.4.2/torch_geometric/nn/conv/message_passing.py#L202)
il layer leggeva direttamente `aggr`. In [PyG 2.7.0](https://github.com/pyg-team/pytorch_geometric/blob/2.7.0/torch_geometric/nn/conv/message_passing.py#L125-L140)
il modulo di aggregazione viene creato nel costruttore. L'assegnazione successiva
del fork lascia attiva la media. La verifica distingue il fork letterale da
quello con il modulo di aggregazione richiesto, come nella
[correzione di Errica](https://github.com/diningphil/gnn-comparison/issues/50#issuecomment-1988223001).
Con i checkpoint di logos i logits coincidono in 27/60 casi prima della
correzione (mean) e in 60/60 dopo. L'adattamento avviene solo nel confronto.

**Ambiente storico.** [Uri Alon documenta PyG 1.4.2 su ENZYMES](https://github.com/diningphil/gnn-comparison/issues/5)
per una prova DiffPool a maggio 2020. Il [file delle dipendenze](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/requirements.txt)
non fissa la versione per la Tabella 2. A parità di archi FA ci sono due
differenze concrete rispetto a quella versione.

- [SAGEConv 1.4.2](https://github.com/pyg-team/pytorch_geometric/blob/1.4.2/torch_geometric/nn/conv/sage_conv.py#L52-L79)
  aggiunge i self-loop mancanti e aggrega dopo una proiezione condivisa.
  [SAGEConv 2.7.0](https://github.com/pyg-team/pytorch_geometric/blob/2.7.0/torch_geometric/nn/conv/sage_conv.py#L120-L144)
  aggrega prima della proiezione e aggiunge una proiezione distinta del nodo.
  La differenza riguarda anche i layer locali e la baseline.
- [GINConv 1.4.2](https://github.com/pyg-team/pytorch_geometric/blob/1.4.2/torch_geometric/nn/conv/gin_conv.py#L45-L50)
  rimuove i self-loop prima della somma. Il [cambiamento del 12 giugno 2020](https://github.com/pyg-team/pytorch_geometric/commit/9a7102237837039befbc0ae5a82496b921b20b6c)
  è successivo alla [prima Tabella 2](https://arxiv.org/pdf/2006.05205v1).
  Con stati 2, 3, 5 ed epsilon zero si ottiene 10 per ciascun nodo prima
  della MLP. In PyG 2.7.0 la diagonale resta e si ottengono 12, 13, 15.

I risultati originali di logos descrivono il protocollo moderno con PyG 2.7.0.
L'uguaglianza degli archi FA non garantisce l'identità delle convoluzioni storiche.

## Operatori PyG 1.4.2

Con `--operators pyg142` il progetto riproduce le operazioni del tag 1.4.2
usate dal fork per grafi omogenei senza pesi sugli archi. Il runtime rimane
PyTorch 2.8 e PyG 2.7.0. Si usa la stessa venv per entrambe le modalità.
Il riferimento storico è motivato dalla [segnalazione di Alon su ENZYMES](https://github.com/diningphil/gnn-comparison/issues/5)
e dalla cronologia riportata sopra. Restano ignoti i seed storici e le
versioni esatte dei singoli esperimenti. L'esecuzione CPU con un thread per
processo è quella verificata. CUDA resta opzionale e può cambiare l'ordine
delle somme in virgola mobile.

| Operazione | `modern` | `pyg142` |
|---|---|---|
| Archi FA | Coppie ordinate con diagonale nell'ultima convoluzione | Identici |
| GraphSAGE | Due proiezioni separate | Una proiezione prima dell'aggregazione, bias dopo e un loop per nodo in coda a ogni layer |
| GIN | Mantiene i loop in ingresso | Rimuove i loop prima di sommare, conserva il termine proprio e il parametro epsilon |
| Massimo di GraphSAGE | Backend di PyG installato | Gradiente al primo massimo, sia per messaggi sia per pooling globale |

In [models/pyg142.py](models/pyg142.py) la matrice GraphSAGE ha forma
`[input, output]`. Pesi e bias sono uniformi fra $-1/\sqrt{input}$ e
$1/\sqrt{input}$ come nel [sorgente](https://github.com/pyg-team/pytorch_geometric/blob/1.4.2/torch_geometric/nn/conv/sage_conv.py).
Nel pilot GraphSAGE passa da 8.838 a 6.118 parametri. GIN resta a 11.838.
Il conteggio è identico tra base e +FA a parità di configurazione.

Il [pooling storico](https://github.com/pyg-team/pytorch_geometric/blob/1.4.2/torch_geometric/nn/glob/glob.py)
richiama [scatter_](https://github.com/pyg-team/pytorch_geometric/blob/1.4.2/torch_geometric/utils/scatter.py).
Per risolvere i pareggi prendiamo come riferimento [il confronto stretto su CPU di torch_scatter 2.0.4](https://github.com/rusty1s/pytorch_scatter/blob/2.0.4/csrc/cpu/reducer.h)
e [il backward basato sull'indice scelto](https://github.com/rusty1s/pytorch_scatter/blob/2.0.4/csrc/scatter.cpp).
Con valori uguali [4, 4], il massimo è 4 ma un gradiente unitario torna come
[1, 0]. `first_max` trova la prima riga vincente per gruppo e feature, poi
`gather` propaga il gradiente soltanto su quella riga. È rilevante quando
tutti i nodi ricevono gli stessi messaggi FA. La 1.4.2 azzerava anche i
massimi inferiori a −10.000. Le somme e le medie mantengono le operazioni
di [torch_scatter](https://github.com/rusty1s/pytorch_scatter/blob/2.0.4/torch_scatter/scatter.py)
equivalenti disponibili oggi.

### Prova breve e campagna storica

```bash
python train.py --operators pyg142 --device cpu --epochs 3 --threads 1
python campaign.py --operators pyg142 --dry-run
python campaign.py --operators pyg142 --model graphsage --dry-run
python campaign.py --operators pyg142 --model gin --dry-run
```

Il pilot usa solo training e validation. I tre conteggi sono rispettivamente
4.120, 1.500 e 2.620 training. Per il benchmark tecnico è disponibile
`python benchmark_parallel.py --operators pyg142 --workers 1 2 --epochs 1`.
Misura 24 selezioni brevi GIN base e controlla la parità dei checkpoint.

Per una campagna lunga, dopo aver concordato il budget, l'esempio seguente
avvia entrambe le varianti di GraphSAGE. Imposta i worker secondo le risorse
disponibili. Usa `--model gin` e un'altra directory per GIN.

```bash
python campaign.py --operators pyg142 --model graphsage --device cpu --threads 1 --workers 2 --output-dir results/graphsage-pyg142
```

Per controllare da un'altra shell, poi riprendere **solo dopo uno stop**
e infine produrre il riepilogo a campagna conclusa, usa rispettivamente

```bash
python campaign.py --status --model graphsage --workers 2 --output-dir results/graphsage-pyg142
python campaign.py --resume --operators pyg142 --model graphsage --device cpu --threads 1 --workers 2 --output-dir results/graphsage-pyg142
python summarize.py --model graphsage --output-dir results/graphsage-pyg142
```

- Le directory predefinite storiche sono `results/pilot-pyg142` e
  `results/benchmark-pyg142`. Per le moderne restano `results/pilot` e
  `results/benchmark`. Con una directory esplicita, `--status` e `--resume`
  leggono gli operatori dal manifest. Se hai usato il percorso predefinito
  storico, ripeti `--operators pyg142` per selezionarlo. Ripeti i filtri di
  modello, variante e fold per mantenere lo stesso perimetro.
- `operators` compare nel manifest, nel log, nelle configurazioni, nel registro
  CSV, nei riepiloghi, nei vincitori e nei checkpoint. `pyg` indica sempre
  la libreria installata. I vecchi run privi del campo sono moderni.
- Non si può riprendere una campagna con operatori diversi. Il controllo
  del checkpoint protegge anche GIN, dove le dimensioni dei pesi coincidono.
  Ogni protocollo ripete la selezione sulla validation. I risultati storici
  e quelli moderni vanno riportati separatamente.

### Due repliche della selezione di GraphSAGE +FA

Il [paper, §4.3 e appendice C](https://arxiv.org/pdf/2006.05205)
riporta le statistiche aggregate su ENZYMES. La
[griglia pubblicata](https://github.com/tech-srl/bottleneck/blob/main/gnn-comparison/config_GraphSAGE.yml)
contiene 72 combinazioni. Il [selettore degli autori](https://github.com/tech-srl/bottleneck/blob/main/gnn-comparison/evaluation/model_selection/HoldOutSelector.py)
scrive `winner_config.json` durante l'esperimento. Non abbiamo trovato i dieci
file della loro esecuzione. Gli ID e i seed seguenti appartengono al progetto.

[replicate_graphsage.py](replicate_graphsage.py) richiede la campagna completa
GraphSAGE base e +FA con operatori `pyg142` in `results/graphsage-pyg142/`.
Il piano A misura la sensibilità al seed di selezione. Mantiene la base del
seed 11 come riferimento fisso. Per +FA ripete tutti i 72 candidati sui dieci
fold con il seed 12, poi con il 13. Ogni selezione usa la propria validation.
Lo script fissa entrambi gli elenchi di vincitori prima dei nuovi test.

I seed finali 21, 22 e 23 restano comuni. Se due selezioni scelgono lo stesso
candidato nello stesso fold, i tre training finali sono condivisi. Il totale
è di 1.440 nuove selezioni e da 0 a 60 nuovi finali. Le tre serie vanno
riportate tutte separatamente. Condividono i test e parte dei training.
Non scegliere il seed che si avvicina di più al paper.

Le due repliche su logos hanno richiesto 15 h 27 min con al massimo 24 worker
da un thread, 1.440 selezioni e 45 riaddestramenti. Con il seed 12 il test
è 59,44 ± 6,43%, con il 13 è 52,50 ± 11,98%. Il divario rimane descrittivo,
dato che i fold e parte dei training sono condivisi.
Per replicare i controlli sui dati scaricati segui la
[verifica delle repliche](report/README.md#verificare-le-repliche-di-graphsage-fa).

Dalla radice del progetto, nell'ambiente della campagna di partenza, il primo
comando verifica l'archivio e mostra il piano. Il secondo avvia entrambe le
repliche. Prima del training devono coincidere anche versioni, dati, codice,
device e thread con il manifest originale.

```bash
python replicate_graphsage.py --dry-run
python -u replicate_graphsage.py --workers 24 --threads 1 --device cpu
```

In alternativa, per lasciarlo in esecuzione in una sessione tmux sul server
con la virtualenv in `.venv`, esegui dalla radice della repo

```bash
tmux new-session -d -s sage-repliche -c "$PWD" \
  '.venv/bin/python -u replicate_graphsage.py --workers 24 >> results/graphsage-fa-replicas.log 2>&1'
tail -f results/graphsage-fa-replicas.log
```

Per leggere lo stato in un altro terminale usa
`python replicate_graphsage.py --status --workers 24`. La stima durante
la selezione esclude i finali. Se il processo si interrompe, aggiungi
`--resume` al comando Python di avvio. Il programma verifica i run completi,
conserva i tentativi incompleti e li ripete dal principio.

In `results/graphsage-fa-replicas/`, le cartelle `seed-12/` e `seed-13/`
contengono i nuovi run con manifest, configurazioni, log e checkpoint.
`winners.json` elenca le scelte per fold, `comparison.json` e `folds.csv`
riportano il confronto finale. Il campo `finals_from` indica il seed della
selezione che ha generato i tre finali. Per controllare una copia scaricata
servono la directory delle repliche completa e l'archivio di partenza.
Usa `replicate_graphsage.py --status` perché `summarize.py` su una singola
cartella non vede i risultati condivisi.

### Che cosa cambia con il seed di selezione?

Su GraphSAGE il seed governa sia pesi e bias iniziali sia le permutazioni
dei grafi. Per il candidato 55 sul fold 9 i seed 11, 12 e 13 danno 17, 17
e 39 risposte corrette sugli stessi 54 grafi di validation. Per distinguere
i due fattori abbiamo incrociato le tre inizializzazioni con i tre ordini
di training prima per due epoche, poi fino all'arresto, sempre senza test.
I seed dei finali restano 21, 22 e 23.

Con i pesi 13 il picco di training nelle prime 500 epoche vale 97,74%,
31,89% e 98,56% rispettivamente con gli ordini 11, 12 e 13. L'ordine 12
dà invece il picco migliore con i pesi 11. Nei nove checkpoint scelti
nessun grafo di training presenta il vettore interamente nullo dopo
la ReLU. Agli ultimi pesi ne troviamo da 458 a 486 su 486.

Vedi [spiegazione per l'orale](IMPLEMENTAZIONE.md#10-seed-di-selezione-e-ordine-dei-batch),
[report, sezioni 5.5–5.6 e 6.3, appendici G–I](report/report.pdf) e
[istruzioni di verifica](report/README.md#verificare-le-nove-traiettorie-del-fold-9).

#### Campagna completa per separare i due fattori

Dalla radice della repo, con la venv attiva, servono le dipendenze del
progetto, `data/ENZYMES.zip` e `data/splits/ENZYMES_splits.json`. La
campagna non richiede i risultati precedenti. Su CPU ci sono nove
combinazioni indipendenti e al massimo nove processi con un thread ciascuno.

```bash
python -u seed_study.py --device cpu --workers 9
```

Per leggere i progressi o rivedere le due matrici a fine campagna esegui

```bash
python seed_study.py --status
```

Per riprendere dopo un'interruzione, dallo stesso ambiente e con gli
stessi sorgenti e dati, esegui

```bash
python -u seed_study.py --device cpu --workers 9 --resume
```

Lo studio [seed_study.py](seed_study.py) fissa GraphSAGE +FA `pyg142`,
fold 9 e candidato 55. Incrocia pesi iniziali 11, 12, 13 e ordini di
training 11, 12, 13. La validation segue la sequenza 11 in tutte le
celle. Il limite è 1.000 epoche, patience 500, monitor `val_acc` con
preferenza per l'ultima epoca a pari accuracy. Il test è escluso.

L'output predefinito è `results/graphsage-fa-seed-study/`.

- `study.json` e `controls.pt` conservano le condizioni e gli stati iniziali
  con le sequenze di permutazioni.
- `init-11/order-13/` è ad esempio la cella con pesi 11 e ordine 13.
  Ogni cella contiene `run.json`, `steps.csv`, `epochs.csv`, `resume.pt`
  e `best.pt`. Stato e checkpoint di ripresa si aggiornano ogni dieci
  epoche e alla fine. Le righe successive all'ultimo checkpoint vengono
  ricalcolate dopo un'interruzione. I risultati conclusi vengono verificati
  e saltati.
- `summary.csv` riporta i nove esiti. `peak_common_pct` è il picco di
  accuracy di training nelle prime 500 epoche. `peak_all_pct` copre
  l'intero training. `val_pct` riguarda il checkpoint scelto.
  `summary.json` aggiunge le medie per riga e colonna e i residui
  di interazione in punti percentuali per picco comune e validation.

Per una prova breve aggiungi `--epochs 12 --output-dir results/seed-pilot`.
In questo caso l'orizzonte comune scende a 12 epoche. Usa lo stesso
`--output-dir` per `--status` o `--resume`. Su una GPU disponibile
puoi usare `--device cuda --workers 1` in una directory distinta.

### Confronto tra Adam storico e moderno

[adam_study.py](adam_study.py) incrocia le nove combinazioni precedenti con
GraphSAGE base e +FA e con due modi di calcolare il primo momento di Adam.
Servono gli stessi dati e lo stesso ambiente di `seed_study.py`. Per isolare
la differenza, entrambi i metodi girano sul PyTorch del progetto.
[Dettagli e limiti del confronto](IMPLEMENTAZIONE.md#11-adam-storico-e-moderno).

Nei 18 confronti completati sul fold 9, la validation media di +FA sale
dal 42,59 al 45,47% con il calcolo storico. Con pesi 11 e ordine 13
guadagniamo 16 risposte su 54, più del saldo complessivo di 14. La
base passa dal 59,26 al 60,70%. Il [report, sezione 7.4 e appendice J](report/report.pdf)
discute la sensibilità alla finestra di selezione e il recupero del
training. Vedi anche i [controlli sui dati scaricati](report/README.md#verificare-il-confronto-dei-due-aggiornamenti-di-adam).

Dalla radice della repo, in una shell con la venv attiva, avvia la campagna
completa su CPU con un thread per processo. Ogni processo esegue una
coppia di training. Su una macchina più piccola riduci `--workers`.

```bash
python -u adam_study.py --device cpu --workers 18
```

Per seguire l'avanzamento da un'altra shell usa

```bash
python adam_study.py --status
```

Per riprendere dopo un'interruzione usa gli stessi dati, sorgenti e
ambiente. È possibile cambiare il numero di processi.

```bash
python -u adam_study.py --device cpu --workers 18 --resume
```

Lo stato si aggiorna dopo la prima epoca, ogni 10 e all'arresto di ciascun
modello. La spunta indica che il singolo training ha terminato, anche
prima dell'epoca 1.000. La ripresa verifica e salta le coppie già concluse.
Ricalcola le epoche successive all'ultimo checkpoint congiunto.

Se trova in `results/graphsage-fa-seed-study/` i nove controlli completi e
compatibili, lo script memorizza le impronte dei log originali e verifica
a fine campagna se i nuovi log +FA moderni sono identici. Le nove
ripetizioni servono per calcolare le distanze a ogni passo. In assenza
dell'archivio si eseguono comunque le 18 coppie e il confronto con i
vecchi log risulta assente.

Scarica l'intera cartella `results/graphsage-adam/` dopo la conclusione.
Puoi controllare la copia locale in sola lettura senza i dati originari.

```bash
python adam_study.py --verify
```

- `study.json` e `controls.pt` identificano condizioni, pesi e permutazioni.
- In `fa/init-13/order-12/`, per esempio, ci sono `run.json`, `resume.pt`
  e `distance.csv`. Sotto `modern/` e `historical/` sono separati i
  log per batch ed epoca e il rispettivo `best.pt`.
- `summary.csv` contiene 36 righe. `paired.csv` riporta 18 differenze
  storico meno moderno in punti percentuali, i passi in comune, il
  primo passo divergente e la distanza relativa all'ultimo passo comune.
  `replay_matches` è vuoto quando manca un riferimento applicabile.
  `summary.json` include le medie delle differenze e l'interazione +FA meno base.

Per una prova breve aggiungi `--epochs 2 --output-dir results/adam-pilot`.
Indica lo stesso `--output-dir` per stato, ripresa e verifica. Su CUDA usa
`--device cuda --workers 1` in una directory distinta. Il riferimento
della campagna precedente è su CPU.

### Diagnosi dei gradienti sul candidato 55

Per ripercorrere i tre assessment CPU del fold 3 servono i dati, il manifest
e i run originali di GraphSAGE +FA pyg142 in `results/graphsage-pyg142`
(`config.json`, `summary.json`, `metrics.csv` e `best.pt`). I risultati pesanti
restano fuori da Git. È una diagnosi di questi run, separata dalla campagna.
Esegui dalla radice con l'ambiente CPU attivo.

```bash
(
  set -e
  export ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1
  for seed in 21 23 22
  do
    python diagnose_gradients.py --seed "$seed"
  done
  python summarize_gradients.py
)
```

Per il grafico facoltativo installa `python -m pip install matplotlib==3.10.6`
e aggiungi `--plot` all'ultimo comando. I due programmi accettano `--campaign`
per gli input e `--output-dir` per la diagnosi (default `results/gradients`).
Le variabili numeriche hanno consentito di ripetere su i9 il calcolo dello
Xeon di logos. Qui oneMKL segnala il ripiego su SSE4.2. Su altre CPU verifica
la coincidenza prima di interpretare i dati. Il programma si ferma alla prima
differenza nelle quattro metriche di train e validation o nei pesi e nello
stato di Adam all'epoca scelta. Il loader di test è simulato con indici fittizi.

Ogni seed ha una directory separata. Il comando riprende da `resume.pt`
ogni 20 epoche e scarta le righe successive a quel salvataggio. Evita due
scrittori sullo stesso seed. `diagnostic.json` conserva ambiente, configurazione,
impronte degli input e dei CSV della replica. Un run completo viene verificato e
saltato. `steps.csv` misura per batch i gradienti prima di Adam e lo spostamento
effettivo dopo Adam. `probe.csv` confronta somma e media nel solo ultimo
layer FA sui pesi di `best.pt` e su tutti i grafi di training a pesi fissi.
Il riepilogo produce `epochs.csv` e `final_probe.csv`. Quest'ultimo misura
il gradiente dei soli grafi con output della ReLU interamente nullo e il
limite di accuracy a rappresentazioni finali fisse. I pesi di fine training
possono differire molto dal checkpoint scelto per la valutazione.

### Confronto controllato sul fold 3

`ablation.py` riaddestra da zero il candidato 55 di GraphSAGE +FA
`pyg142`. Per ciascuno dei seed 21, 22 e 23 esegue quattro condizioni.

| Nome | Unica variazione rispetto a `original` |
|---|---|
| `original` | Controllo con tre somme e ReLU |
| `mean` | Media nella sola convoluzione finale FA, inclusa la diagonale |
| `clip` | Clipping della norma L2 globale a 1 fra backward e Adam |
| `leaky` | LeakyReLU con pendenza 0,01 dopo `fc1` |

Servono lo ZIP e gli split descritti sopra. I risultati storici servono
solo per il controllo aggiuntivo `--verify-original`. I file prodotti
sono separati da quelli della Tabella 2. Il confronto usa training e
validation, senza inferenza sul test. L'ordine degli shuffle segue la
diagnosi precedente. La durata massima è di 1.000 epoche, con patience
500 e ultimo pareggio sulla massima accuracy di validation.

Su Linux o WSL, dalla radice con il virtualenv CPU attivo, imposta queste
variabili in ogni shell usata per training, ripresa e verifica dei pesi.
Sono le impostazioni del confronto CPU locale con logos.

```bash
export ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python ablation.py --device cpu --workers 12 --epochs 6 --output-dir results/ablation-pilot
python summarize_ablation.py --output-dir results/ablation-pilot --verify-weights
```

Per la prova completa esegui il primo comando di seguito. Il secondo
mostra da un'altra shell l'ultimo salvataggio per seed. Usa il terzo
solo dopo uno stop, con gli stessi parametri e la stessa directory.

```bash
python ablation.py --device cpu --workers 12
python ablation.py --status
python ablation.py --device cpu --workers 12 --resume
```

Si può ridurre `--workers` fino a 1, anche alla ripresa. Su CUDA usa
`--device cuda --workers 1` in una directory distinta. `--device auto`
risolve il device come in `train.py`. Per il confronto con logos usa CPU.
Il codice blocca due scrittori nella stessa directory. Salva ogni 10
epoche modello, Adam, generatore casuale di torch, migliore checkpoint
e posizione dei CSV. Alla ripresa scarta le righe oltre l'ultimo stato
salvato e verifica le impronte dei run completi. Uno stop brusco può
lasciare lo stato `RUNNING` nel file. `--status` legge il registro, senza
interrogare i processi. Dopo uno stop si riparte con `--resume`.

A fine prova genera la tabella per seed. Per il grafico facoltativo
installa Matplotlib come per la diagnosi. Il secondo comando aggiunge
il confronto con i risultati di logos se disponibili localmente.

```bash
python summarize_ablation.py --verify-weights
python summarize_ablation.py --verify-weights --verify-original results/graphsage-pyg142 --plot
```

- `results/ablation/study.json` registra protocollo, dati, hash del codice,
  ambiente numerico e interventi. Ogni sottocartella `<condizione>/seed-XX`
  ha `run.json`, `steps.csv`, `epochs.csv`, `resume.pt` e `best.pt`.
  Per ricaricare un checkpoint usa `StudyModel` con il suo `arm` e i
  parametri del manifest. Lo `state_dict` da solo non registra la scelta
  dell'attivazione o della riduzione.
- `comparison.csv` include la validation al checkpoint, la differenza
  rispetto allo stesso seed originale in punti percentuali, il training
  online, i gradienti e la quota di grafi con vettore nullo dopo
  l'attivazione. `tail_*` riguarda le ultime 50 epoche del singolo run.
  `common_*` riguarda le ultime 50 epoche dell'intervallo comune ai 12 run.
  Nei pilot più brevi si usano tutte le epoche disponibili.
- Il riepilogo verifica integrità, pesi iniziali identici per seed,
  permutazioni di train e validation, stopping e norme applicate.
  `--verify-weights` ricalcola la validation sullo stesso device e con
  lo stesso ordine. `--verify-original` verifica tutte le metriche dei
  controlli e, se completi, pesi e Adam al checkpoint storico. Un ambiente
  numericamente diverso può causare differenze anche a parità di seed.
  `--plot` crea `comparison.png`.

#### Ripetere il confronto sui fold 7 e 9

`--fold` sceglie uno split da 0 a 9. In assenza del flag il valore
predefinito è 3, con risultati in `results/ablation`. Gli altri fold
usano `results/ablation-fold-N`. I comandi seguenti usano le stesse
variabili CPU sopra indicate e mantengono il candidato 55 per tutte le
condizioni. Avvia un fold alla volta con 12 processi.

```bash
for fold in 7 9
do
  python ablation.py --fold "$fold" --device cpu --workers 12 || break
done
python summarize_ablation.py --fold 7 --verify-weights --verify-original results/graphsage-pyg142 --plot
python summarize_ablation.py --fold 9 --verify-weights --plot
```

Il controllo originale del fold 7 ha un corrispondente nella campagna
di riferimento. Sul fold 9 era stato selezionato il candidato 57, con
media in tutte e tre le convoluzioni. Qui usiamo il 55, con somme in
tutte le convoluzioni nel controllo e media nella sola ultima per `mean`.
`--verify-original` segnala la differenza di candidato. `--verify-weights`
resta applicabile a entrambi i fold, perché riesegue solo la validation
dei rispettivi checkpoint.

Esempio per il pilot, lo stato della prova completa e la ripresa del fold
7 dopo un'interruzione. Per il fold 9 sostituisci 7 con 9 anche nel percorso.

```bash
python ablation.py --fold 7 --workers 12 --epochs 3 --output-dir results/ablation-pilot-fold-7
python ablation.py --fold 7 --status
python ablation.py --fold 7 --workers 12 --resume
```

Se `--output-dir` e `--fold` sono entrambi espliciti, il programma
controlla la corrispondenza con il manifest esistente. Nel riepilogo
`first_half_silent` indica la prima epoca con più del 50% di grafi con
attivazioni tutte nulle e resta vuota se la soglia non è stata superata.
Un superamento momentaneo da solo non identifica un collasso persistente.

### Confronto indipendente con i sorgenti storici

Usare la stessa shell e la variabile `ref_dir` della sezione precedente
[Verifica FA](#verifica-fa-contro-il-codice-pubblicato). Gli otto file
seguenti sono di sola verifica e non servono per addestrare i modelli.

```bash
pyg_dir=$(mktemp -d)
pyg_url=https://raw.githubusercontent.com/pyg-team/pytorch_geometric/1.4.2/torch_geometric
for module in utils/num_nodes utils/loop utils/sparse nn/inits nn/conv/message_passing nn/conv/sage_conv nn/conv/gin_conv nn/glob/glob; do
    curl -fsSL "$pyg_url/$module.py" -o "$pyg_dir/$(basename "$module").py" || break
done
python verify_fa.py "$ref_dir" --pyg142-dir "$pyg_dir" --train-batch --adam
```

Lo script controlla gli hash prima di caricare il codice. Risolve gli import
del tag e usa le vecchie convoluzioni nel fork. La vecchia estensione binaria
è sostituita da una riduzione di riferimento con `torch.max(dim=0)` per
ciascun gruppo, indipendente da `first_max`, e `scatter_add_` per le somme.
Si provano le 400 combinazioni su un batch sintetico e, con `--train-batch`,
anche sui primi quattro grafi di training del fold 0, in train ed eval.
Ciascun confronto verifica archi, logits, stato e gradienti con tolleranza
zero. Con `--adam` confrontiamo anche due passi consecutivi su 18 casi
storici del fold 0, con batch di training da 32 o 128. Si verificano anche
i pesi dopo gli aggiornamenti e i momenti di Adam. Le due implementazioni
usano lo stesso Adam corrente. Non si deduce l'identità di interi training su librerie
del 2020. L'opzione `--campaign` di `verify_fa.py` è riservata alla verifica
dei checkpoint moderni di logos descritta sopra.

## Campagna ENZYMES

Con ambiente e dati preparati come sopra, controlla il piano dalla radice del
progetto. `--dry-run` conta i lavori richiesti senza creare output o addestrare.

```bash
python campaign.py --dry-run
python campaign.py --model gin --variant fa --fold 0 --dry-run
```

Il primo comando conta 4.120 training. Il secondo ne conta 131. Dopo aver
concordato il budget, per avviare l'intera campagna su CPU esegui

```bash
python campaign.py --device cpu --threads 1
```

Il programma procede in sequenza per impostazione predefinita. Scrive in `results/benchmark`. Per usare
un'altra cartella specifica `--output-dir` anche nelle chiamate successive.
Con `--device auto` sceglie CUDA se disponibile. Per una campagna ripetibile
mantieni lo stesso dispositivo e numero di thread.

| Obiettivo | Comando |
| --- | --- |
| Solo GIN, entrambe le varianti, nuova directory | `python campaign.py --model gin --output-dir results/gin` |
| Solo GIN +FA sui fold 0 e 1 | `python campaign.py --model gin --variant fa --fold 0 1 --output-dir results/gin-fa` |
| Solo selezione, al massimo due nuovi training | `python campaign.py --selection-only --max-runs 2 --output-dir results/prova-griglia` |
| Continuare quella campagna includendo la fase finale | `python campaign.py --resume --output-dir results/prova-griglia` |
| Ispezionare la campagna principale | `python campaign.py --status` |
| Riprendere la campagna principale | `python campaign.py --resume --device cpu --threads 1` |
| Calcolare la tabella completa | `python summarize.py` |
| Riepilogare solo GIN dopo i suoi 10 fold | `python summarize.py --model gin --output-dir results/gin` |

I filtri delimitano una singola chiamata. Per continuare solo quel sottoinsieme
ripetili con `--resume`. Puoi anche completare la stessa directory senza filtri.
`--max-runs` limita il numero di nuovi training, ciascuno fino a 1000 epoche.
Usa il pilot per prove da poche epoche. `--status` mostra il conteggio nel
perimetro richiesto e, se possibile, una stima basata sulla durata media dei
run conclusi. La stima cambia con architettura, batch e arresto anticipato.

### Training paralleli su CPU

Per una nuova campagna su questo PC il punto di partenza consigliato è
**6 processi da 1 thread**. `--workers` limita il numero di training simultanei.
`--threads` specifica i thread PyTorch per ciascun training. Si può cambiare
`--workers` alla ripresa lasciando invariato `--threads`. Per CUDA usa un solo
processo. Con `--device auto` su una macchina con GPU indica esplicitamente
`--device cpu` se vuoi usare più processi.

```bash
# Nuova campagna dopo aver concordato il budget
python campaign.py --device cpu --workers 6 --threads 1
# Stato con stima indicativa per 6 processi
python campaign.py --status --workers 6
# Dopo un'interruzione si può anche ridurre il parallelismo
python campaign.py --resume --device cpu --workers 4 --threads 1
```

Il limite `--max-runs` vale per l'intero comando. Anche con un solo fold
possono partire più configurazioni insieme. Il coordinatore aspetta la fine
della selezione per quel fold, modello e variante prima di scegliere il vincitore.
I tre training finali possono essere contemporanei. La stima del tempo rimasto
usa la media dei run conclusi divisa per il parallelismo richiesto, limitato ai
lavori residui. Può essere ottimistica vicino alle barriere fra fasi.

La CLI identifica modello, variante, fold, candidato, seed e PID. Ogni tentativo
ha una directory separata e un proprio log. Il coordinatore aggiorna i
[registri CSV](#registro-degli-esperimenti) sotto lock circa ogni 60 secondi
e una volta alla chiusura. Con Ctrl+C smette di distribuire lavori.
I processi in training si fermano tra epoche, lasciando intatti i salvataggi.
Attendi la chiusura prima di riprendere. Se un run fallisce, l'eccezione
raggiunge il coordinatore e vengono fermati anche i lavori ancora in corso.
Un training concluso durante la chiusura resta valido.

### GIN su logos con operatori storici

La campagna del 24–25 dicembre 2026 ha richiesto 17 h 52 min su logos con 24 processi
a un thread. Per ripeterla in una directory vuota e generare il riepilogo usa

```bash
python campaign.py --model gin --operators pyg142 --device cpu --workers 24 --threads 1 --output-dir results/gin-pyg142
python summarize.py --model gin --output-dir results/gin-pyg142
```

Per una copia completa già scaricata basta il secondo comando. Vedi anche i
[controlli dei checkpoint e della selezione](report/README.md#verificare-i-checkpoint-gin).

### GIN base con griglia limitata al pooling per somma

Il controllo esplorativo [gin_sum.py](gin_sum.py) richiede l'intera campagna
in `results/gin-pyg142`. Per ogni fold filtra i 64 candidati con pooling
`sum`, conservando gli ID, le metriche di validation e la regola di spareggio
del benchmark. Se il vincitore coincide, riusa i tre riaddestramenti di logos.
Altrimenti allena il nuovo vincitore con i seed 21, 22 e 23. La selezione
resta separata dal test. Sono possibili variazioni anche della profondità,
del batch o di altri iperparametri insieme al pooling.

Sui dieci fold la base passa da 66,94 ± 4,78% a 67,56 ± 5,39%. Nei fold 1, 5 e 8
il vincitore cambia. I nove riaddestramenti locali hanno richiesto 6 min 59 s
sul Core i9-13900H. La sezione 9.3 del report presenta questo controllo separatamente
dal confronto principale con +FA.

Per ripetere su CPU il controllo del 25 dicembre con le opzioni numeriche
usate per confrontare il PC locale con lo Xeon, dalla radice con la venv attiva

```bash
export ATEN_CPU_CAPABILITY=default MKL_ENABLE_INSTRUCTIONS=AVX
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python gin_sum.py --workers 9
```

Per una nuova esecuzione serve una directory di destinazione inesistente.
I log, i checkpoint e il piano di selezione in `study.json` restano separati in
`results/gin-base-sum-pyg142/`. Dopo un'interruzione usa lo stesso ambiente e
`python gin_sum.py --workers 9 --resume`. I run completi vengono verificati,
quelli incompleti ripartono dalla prima epoca. Dopo la chiusura del processo,
`python gin_sum.py --status` controlla i risultati e rigenera il riepilogo se
completo, senza allenare. `gin-base-sum-folds.csv` distingue le misure riusate
da quelle aggiuntive e confronta le medie con quelle della griglia completa.
Per verificare le metriche dei nuovi checkpoint usa
`python -m report.verifica_gin --sum-only` con le stesse opzioni CPU.

### Benchmark CPU di GIN su logos

Per scegliere i worker prima di una campagna GIN con gli operatori storici,
esegui dalla radice con la venv attiva, preferibilmente a macchina libera.
Il [benchmark](benchmark_parallel.py) usa soltanto training e validation del
fold 0, seed 11. Non avvia la campagna principale.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python benchmark_parallel.py --operators pyg142 --variant both \
  --workers 12 16 24 --threads 1 --candidates 48 --epochs 15 --repeats 3 \
  --output-dir benchmarks
```

Il programma estrae sei candidati per ognuna delle otto combinazioni di
batch (32 o 128) e architettura. Conserva gli ID e l'ordine della griglia.
I 48 candidati sono gli stessi per base e +FA. 48 è divisibile per tutti e
tre i valori di worker. Ogni giro cambia l'ordine dei valori. Si misurano
9 prove di 96 training ciascuna, per un totale di 864 training brevi.
Con `--variant fa` si può misurare la sola +FA. Per includere 32 worker
si può usare `--workers 12 16 24 32 --candidates 96`.

La classifica finale ordina i worker per mediana dei tempi totali a
processi già avviati. Per ogni prova somma i tempi delle varianti prima
di calcolare la mediana. Se gli intervalli minimo–massimo si sovrappongono,
il vantaggio potrebbe essere sensibile al carico della macchina. Il picco
RSS è quello del singolo processo più esigente e non influenza la classifica.
Il numero consigliato riguarda la selezione. Nei tre riaddestramenti finali
di un fold possono lavorare al massimo tre processi.

La directory `benchmarks/<timestamp>/` è separata da `results/` per tenere
i training brevi fuori dalle scansioni delle campagne. Il benchmark scrive
log e checkpoint per ogni run e ricostruisce il registro locale a fine prova.

- `plan.json` registra le opzioni, gli ID dei candidati e le impronte del codice e del protocollo.
- `timings.json` conserva ogni prova verificata. `seconds` include caricamento, avvio,
  riscaldamento e chiusura del pool. `speedup` usa il tempo complessivo della prima
  prova come riferimento. `variant_seconds` misura le varianti a pool pronto.
- `ranking.json` contiene la classifica finale, i tempi mediani per variante e
  l'intervallo osservato per il totale.

Ogni prova viene confrontata con la prima, anche quando il riferimento è
parallelo. Devono coincidere le metriche di ogni epoca, esclusi i tempi, e il
contenuto di ogni `best.pt` a tolleranza zero. I controlli successivi alla
misura sono esclusi dai tempi. Dopo uno stop ripeti lo stesso comando
aggiungendo `--resume benchmarks/<timestamp>` con il percorso stampato a
inizio esecuzione. Le prove complete vengono ricontrollate. La prova
interrotta riparte per intero per avere un unico intervallo di misura.

Per la prova breve originale, con GIN base, operatori moderni e i primi
24 candidati per sei epoche, usa

```bash
python benchmark_parallel.py --workers 1 4 6 8 12 --threads 1
```

Senza `--output-dir` il percorso è `benchmarks/parallel/<timestamp>/`.
Prima dell'aggiunta del riscaldamento, sul PC locale i 24 training hanno
richiesto 19,53 s in sequenza e 9,49 s con sei processi da un thread. I tempi
di campagne lunghe possono differire per composizione della griglia, durata
dei training e aggiornamento del registro globale.

### Cosa viene riprodotto

Il riferimento è la [Tabella 2 e Appendice C di Alon e Yahav](https://arxiv.org/pdf/2006.05205)
con i [fold di Errica et al.](https://github.com/diningphil/gnn-comparison/blob/c524e97193e31195370efc2c3c344dd1d8f5c460/data_splits/CHEMICAL/ENZYMES_splits.json).
Le baseline della tabella provengono da Errica. Qui riaddestriamo anche le
baseline per confrontarle con +FA nelle stesse condizioni. Per replicare solo
il lato riaddestrato dagli autori usa `--variant fa`.

| Modello | Griglia per fold e variante | Selezioni su 10 fold, base e +FA | Training finali |
| --- | ---: | ---: | ---: |
| [GIN](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/config_GIN.yml) | 128 | 2.560 | 60 |
| [GraphSAGE](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/config_GraphSAGE.yml) | 72 | 1.440 | 60 |

L'Appendice C riporta 72 configurazioni per tipo di GNN. Usiamo tutte le
combinazioni dei file pubblici in [configs/benchmark.json](configs/benchmark.json),
in ordine YAML, incluse le quattro liste di larghezze di GIN. Evita di
riordinare le chiavi. I seed 11 per la selezione e 21, 22, 23 per i training
finali sono scelte locali abbinate tra base e +FA. I seed storici, la versione
esatta del loader e l'ambiente originale non sono certificabili. Le versioni
locali e le differenze di PyG vanno considerate nel confronto.

1. Per ogni combinazione di modello, variante e fold si usa l'holdout
   predefinito da 486 grafi di training e 54 di validation. I 60 grafi di test
   rimangono esclusi dalla selezione. Tutti i loader usano una permutazione
   di `torch.randperm` come nel [sampler di Errica](https://github.com/diningphil/gnn-comparison/blob/c524e97193e31195370efc2c3c344dd1d8f5c460/datasets/sampler.py).
2. Adam, weight decay zero, cross-entropy, nessun clipping, massimo 1000 epoche,
   patience 500. Solo GIN usa StepLR ogni 50 epoche con fattore 0,5.
   Il criterio varia tra loss minima e accuracy massima di validation.
   [Patience](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/models/utils/EarlyStopper.py)
   premia l'ultima epoca a pari merito. Fra i candidati il
   [selettore](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/evaluation/model_selection/HoldOutSelector.py)
   massimizza sempre la validation accuracy all'epoca scelta. A parità vince l'ID più alto.
3. I tre training finali ripartono da zero con il vincitore e lo stesso split.
   Come nel [wrapper](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/models/gnn_wrapper/NetWrapper.py)
   solo in questa fase ogni epoca esegue training, eventuale scheduler,
   test e validation. Il test non guida alcuna decisione. Conserviamo il test
   dell'epoca scelta dalla validation. Con il dropout iniziale di GIN un nuovo
   forward può differire. Anche l'ordine delle valutazioni consuma casualità.
4. [Come nell'assessment](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/evaluation/risk_assessment/K_Fold_Assessment.py)
   `summarize.py` calcola la media dei tre seed per fold, poi media e deviazione
   standard delle dieci medie con `ddof=0`. Scrive `table2.json` e
   `table2-folds.csv` in percentuale, con differenze FA meno base in punti
   percentuali nel JSON. I riepiloghi filtrati hanno un suffisso dedicato.
   Le serie incomplete vengono rifiutate.

### Ripresa e integrità dei risultati

`campaign.json` conserva la griglia espansa, seed, device, thread, versioni
e hash di codice, ZIP e split. La campagna rigenera la cache PyG dallo ZIP
verificato. In `winners/<modello>/<variante>/fold-<n>.json` trovi i vincitori.
Per il resume fanno fede i riepiloghi dei run e i relativi file. Il CSV
è rigenerabile. Una directory ammette una sola campagna attiva.

`--resume` salta i training completati e controllati, conserva i tentativi
precedenti e riavvia dal seed iniziale quelli interrotti o falliti. La ripresa
avviene **per training**. `best.pt` rappresenta la migliore epoca secondo
validation e non contiene lo stato completo per ripartire dall'ultimo batch.
In parallelo vanno ripetuti i training rimasti incompleti. Dopo un arresto
forzato un tentativo può restare `RUNNING`. Un cambio di protocollo, un
completamento duplicato o un file incoerente bloccano il riuso. Anche i
sorgenti devono corrispondere. Per le campagne moderne ENZYMES le
[coppie di impronte verificate](configs/resume_compatibility.json) consentono
di riprendere le revisioni sequenziale e parallela precedenti a parità di
ambiente, griglia, dati, device e thread. Per ENZYMES è inoltre ammessa
la [transizione verificata verso il codice con NCI1](configs/enzymes_extension.json)
con gli stessi operatori. Per entrambi i dataset le
[impronte dei cambi di registro](configs/registry_compatibility.json)
consentono di riprendere le campagne delle revisioni elencate, solo in avanti.
È l'unica eccezione all'identità dei sorgenti per NCI1.
Il manifest originario resta
intatto e i nuovi run salvano gli hash aggiornati in `execution_sources`.
Per una configurazione diversa usa una nuova directory. Conserva la versione
dei sorgenti usata all'avvio.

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
Nella campagna il nome dell'ultima directory include anche candidato e PID.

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

Ogni run scrive subito il proprio `summary.json` all'avvio e alla chiusura.
Il registro **`experiments.csv`** nella cartella scelta con `--output-dir`
identifica ogni tentativo tramite il percorso relativo `run_dir`. Per campagne
e pilot sotto `results/` esiste anche il registro **`results/experiments.csv`**.

- `train.py` aggiorna i registri all'avvio e alla chiusura di ogni run.
- `campaign.py` li aggiorna da un thread del coordinatore circa ogni 60 secondi,
  anche con un solo worker o se nessun training si è ancora concluso. Al termine,
  dopo Ctrl+C o in caso di errore, attende i worker ed esegue un ultimo aggiornamento.
  Il primo CSV può quindi comparire dopo circa un minuto. I log, le metriche e i
  checkpoint dei singoli run seguono la consueta frequenza di scrittura.
  `--status` e `--resume` verificano i riepiloghi e gli artefatti anche se il
  CSV manca o è in ritardo.
- `benchmark_parallel.py` scrive solo il registro locale a fine prova, fuori
  dall'intervallo cronometrato.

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
l'apertura del registro. Per ripetere una prova del pilot usa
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
model, _, _ = build_model(name, variant, config["models"][name], device,
                          operators=config.get("operators", "modern"))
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

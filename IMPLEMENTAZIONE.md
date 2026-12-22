# Piano di implementazione

Segui le fasi in ordine. Per ogni fase esegui il controllo indicato prima di passare
alla successiva. Aggiorna il README con i comandi provati e il registro Windows
in PIANO.md con esiti, tempi e decisioni.

## Come orientarsi

| Se vuoi cambiare… | Apri |
| --- | --- |
| Dataset, seed, batch, epoche o iperparametri di prova | [configs/pilot.json](configs/pilot.json) |
| Lettura dei grafi e creazione dei batch | [dataset.py](dataset.py) |
| Controlli degli indici | [data_split.py](data_split.py) e [tests/test_data_split.py](tests/test_data_split.py) |
| Connessioni dell'ultimo layer | [models/fa.py](models/fa.py) |
| Architettura e classificazione | [models/gin.py](models/gin.py) o [models/graphsage.py](models/graphsage.py) |
| Aggiornamento dei pesi e arresto | [training.py](training.py) |
| Parametri da terminale ed esecuzione | [train.py](train.py) |
| Calcolo delle statistiche finali | [summarize.py](summarize.py) |

Tieni una classe PyTorch per architettura e funzioni brevi per il resto.
Usa un flag per +FA, così base e variante condividono tutti i pesi a parità di
inizializzazione. Ogni esperimento addestra una nuova istanza. Commenta le scelte
che dipendono dal paper e le dimensioni dei tensori nei passaggi meno intuitivi.

## 1. Ambiente e dati

- [x] Creare struttura, ambiente virtuale e configurazione del pilot. Verificare la risoluzione delle dipendenze CPU.
- [x] Installare le dipendenze e verificare gli import. PyTorch Geometric è usato per loader e convoluzioni.
- [x] Partire da ENZYMES. Confrontare ordine, filtri, feature continue, etichette e direzione degli archi con il loader di Errica prima di usare gli split. Registrare URL, revisione e SHA-256 degli split.
- [x] Verificare su indici sintetici che un fold copra il dataset senza duplicati.
- [x] Applicare il controllo ai dieci fold reali. Verificare che ogni grafo compaia nel test una sola volta nell'intera procedura. Mescolare train, validation e test separatamente come nel benchmark.
- [ ] Esperimento facoltativo. Ripetere i run con `--no-shuffle-eval` a parità di modello, variante, fold, seed e iperparametri. Confrontare loss, accuracy di validation ed epoca selezionata senza usare il test per scegliere la configurazione.

**Controllo** — Per ENZYMES attendiamo 486/54/60 grafi. Stampare forma di x,
edge_index, batch e y del primo batch. Verificare che le etichette siano indici di classe.

## 2. Un batch attraverso i due modelli

- [x] In fa.py generare le coppie ordinate interne a ogni grafo, diagonale compresa, sul device del batch. Usare questi archi solo nell'ultima convoluzione. Controllare la gestione dei self-loop nei layer PyG.
- [x] Implementare prima GIN con somma dei contributi di classificazione dei vari livelli, poi GraphSAGE con aggregazione mean, concatenazione dei livelli e max pooling per grafo. Confrontare il codice col benchmark e annotare le differenze dagli articoli.
- [x] Entrambi ricevono un batch e restituiscono logits di forma [numero_grafi, numero_classi]. La cross-entropy riceve direttamente i logits.

**Controllo** — Eseguire tests/test_models.py. Su grafi da 3 e 5 nodi verificare
34 archi FA distinti, nessun arco fra grafi, input invariato, stesso numero di
parametri fra varianti, output ripetibile in eval e gradienti finiti.

## 3. Un training breve

- [x] In training.py separare train_epoch, evaluate e fit. Usare Adam, weight decay zero e cross-entropy. Per GIN usare StepLR. Calcolare le medie pesando ogni batch per il numero di grafi.
- [x] In train.py leggere il JSON con json e gli override con argparse. Dare precedenza alla CLI. Esporre dataset, modello, variante, fold (da 0), seed, batch, epoche, thread, output e --device auto|cpu|cuda. In auto preferire CUDA se disponibile. Segnalare CUDA richiesta ma assente.
- [x] Fissare seed Python, NumPy e torch prima di creare modello e loader. Spostare modello e batch sullo stesso torch.device. Salvare il miglior checkpoint per validation loss e ricaricarlo con map_location.
- [x] Creare una directory distinta sotto results/ per dataset, modello, variante, fold, configurazione e seed. Evitare sovrascritture. Salvare configurazione risolta, versioni, device, thread, hash degli split, metriche per epoca, tempi, memoria e checkpoint.

**Controllo eseguito** — Verificato su CPU che un passo modifichi i pesi e che il checkpoint
ricaricato produca gli stessi logits in eval. Eseguito il pilot di tre epoche
sulle quattro combinazioni, usando solo train e validation.

**Ancora da fare** — Confrontare 1 e 4 thread.
Ripetere su NCI1 per stimare il costo. Nessuna scelta di iperparametri dai pilot.

### Piano di implementazione del registro degli esperimenti · 22/12/2026

1. Salvare un riferimento CPU del pilot prima delle modifiche. Usare lo stesso seed e gli stessi split a fine lavoro per controllare metriche e pesi.
2. Isolare in `experiment_log.py` i due handler di logging, la raccolta delle informazioni di ambiente e l'indice `experiments.csv`. Conservare i formati già letti dai notebook e dai comandi del README.
3. In `train.py` registrare inizio, configurazione, risorse, stato finale ed eventuale traceback. In `training.py` tracciare epoche, variazioni del learning rate, checkpoint ed early stopping senza iterazioni aggiuntive sui loader.
4. Verificare su CPU esiti positivi, eccezioni, interruzioni, separazione dei log e coerenza del registro. Controllare le quattro combinazioni del pilot senza valutare il test.
5. Documentare comandi, limiti e controlli nel README e nelle schede di studio su Windows.

**Verifica del 22/12/2026** — Eseguiti i cinque passaggi. Nel [registro](README.md#registro-degli-esperimenti)
ogni esecuzione ha una riga, anche a parità di modello e seed. Confrontati
`results/logging-before` e `results/logging-verified` su CPU, fold 0, seed 11.
Le 12 righe delle metriche coincidono esclusa la durata. Coincidono anche
i quattro checkpoint caricati con `torch.load`, inclusi pesi, buffer, Adam e
scheduler. Picco di RAM del processo finale 320,3 MiB. Si tratta di verifiche
tecniche da escludere dall'aggregazione sperimentale.

Superati 21 test con `OMP_NUM_THREADS=1 python -m unittest discover -s tests -q`.
Verificati anche notebook 05, esempio README, Ctrl+C durante un run, aggiornamento
dell'indice da due processi e rigenerazione dai riepiloghi. CUDA non provata.

## 4. Campagna e riepilogo

- [ ] Concordare il budget misurato e salvare una configurazione separata dal pilot. Proposta di 2–4 candidati per metodo, stesso budget per base e +FA. Fissare prima seed, patience, limite di epoche e criterio di pareggio.
- [ ] Per ogni fold e variante selezionare con validation accuracy al checkpoint scelto. Riaddestrare il vincitore con tre nuovi seed abbinati fra varianti. Valutare il test solo a selezione conclusa.
- [ ] In summarize.py controllare che tutti i risultati attesi siano presenti una sola volta. Media sui seed per fold, poi media e deviazione standard (ddof=0) sui dieci fold. Calcolare anche FA meno base per fold in punti percentuali.

**Controllo** — Verificare i calcoli su valori sintetici, rigenerare la tabella dai
risultati salvati e riprovare il README in un ambiente pulito. Documentare la griglia
ridotta e ogni altra differenza dal protocollo originale.

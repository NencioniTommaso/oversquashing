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
- [ ] Installare le dipendenze e verificare gli import. PyTorch Geometric è la scelta proposta per loader e convoluzioni.
- [ ] Partire da ENZYMES. Confrontare ordine, filtri, feature continue, etichette e direzione degli archi con il loader di Errica prima di usare gli split. Registrare URL, revisione e SHA-256 degli split.
- [x] Verificare su indici sintetici che un fold copra il dataset senza duplicati.
- [ ] Applicare il controllo ai dieci fold reali. Verificare che ogni grafo compaia nel test una sola volta nell'intera procedura. Costruire tre DataLoader con shuffle solo per il training.

**Controllo** — Per ENZYMES attendiamo 486/54/60 grafi. Stampare forma di x,
edge_index, batch e y del primo batch. Verificare che le etichette siano indici di classe.

## 2. Un batch attraverso i due modelli

- [ ] In fa.py generare le coppie ordinate interne a ogni grafo, diagonale compresa, sul device del batch. Usare questi archi solo nell'ultima convoluzione. Controllare la gestione dei self-loop nei layer PyG.
- [ ] Implementare prima GIN con somma dei contributi di classificazione dei vari livelli, poi GraphSAGE con aggregazione mean, concatenazione dei livelli e max pooling per grafo. Confrontare il codice col benchmark e annotare le differenze dagli articoli.
- [ ] Entrambi ricevono un batch e restituiscono logits di forma [numero_grafi, numero_classi]. La cross-entropy riceve direttamente i logits.

**Controllo** — Aggiungere tests/test_models.py. Su grafi da 3 e 5 nodi verificare
34 archi FA distinti, nessun arco fra grafi, input invariato, stesso numero di
parametri fra varianti, output ripetibile in eval e gradienti finiti.

## 3. Un training breve

- [ ] In training.py separare train_epoch, evaluate e fit. Usare Adam, weight decay zero e cross-entropy. Per GIN usare StepLR. Calcolare le medie pesando ogni batch per il numero di grafi.
- [ ] In train.py leggere il JSON con json e gli override con argparse. Dare precedenza alla CLI. Esporre dataset, modello, variante, fold (da 0), seed, batch, epoche, thread, output e --device auto|cpu|cuda. In auto preferire CUDA se disponibile. Segnalare CUDA richiesta ma assente.
- [ ] Fissare seed Python, NumPy e torch prima di creare modello e loader. Spostare modello e batch sullo stesso torch.device. Salvare il miglior checkpoint per validation loss e ricaricarlo con map_location.
- [ ] Creare una directory distinta sotto results/ per dataset, modello, variante, fold, configurazione e seed. Evitare sovrascritture. Salvare configurazione risolta, versioni, device, thread, hash degli split, metriche per epoca, tempi, memoria e checkpoint.

**Controllo** — Verificare su CPU che un passo modifichi i pesi e che il checkpoint
ricaricato produca gli stessi logits in eval. Eseguire il pilot di tre epoche
sulle quattro combinazioni, usando solo train e validation. Confrontare 1 e 4 thread.
Ripetere su NCI1 per stimare il costo. Nessuna scelta di iperparametri dai pilot.

## 4. Campagna e riepilogo

- [ ] Concordare il budget misurato e salvare una configurazione separata dal pilot. Proposta di 2–4 candidati per metodo, stesso budget per base e +FA. Fissare prima seed, patience, limite di epoche e criterio di pareggio.
- [ ] Per ogni fold e variante selezionare con validation accuracy al checkpoint scelto. Riaddestrare il vincitore con tre nuovi seed abbinati fra varianti. Valutare il test solo a selezione conclusa.
- [ ] In summarize.py controllare che tutti i risultati attesi siano presenti una sola volta. Media sui seed per fold, poi media e deviazione standard (ddof=0) sui dieci fold. Calcolare anche FA meno base per fold in punti percentuali.

**Controllo** — Verificare i calcoli su valori sintetici, rigenerare la tabella dai
risultati salvati e riprovare il README in un ambiente pulito. Documentare la griglia
ridotta e ogni altra differenza dal protocollo originale.

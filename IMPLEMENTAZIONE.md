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
| Griglie ordinate e seed per la Tabella 2 | [configs/benchmark.json](configs/benchmark.json) e [protocol.py](protocol.py) |
| Orchestrazione, resume e verifiche dei run | [campaign.py](campaign.py) e [campaign_store.py](campaign_store.py) |
| Processi CPU e prove di equivalenza | [parallel_runs.py](parallel_runs.py) e [benchmark_parallel.py](benchmark_parallel.py) |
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

**Estensione facoltativa** — Ripetere su NCI1 se incluso nel budget. Nessuna scelta di iperparametri dai pilot.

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

### Piano prima dello sviluppo · 22/12/2026

Obiettivo confermato per ENZYMES, Tabella 2. Ricostruire il percorso dei sorgenti
pubblici mantenendo disponibile il pilot. La proposta di ridurre la griglia a
2–4 candidati rimane un'alternativa per un eventuale budget ridotto.

1. **Specificare il protocollo.** Trascrivere in JSON le griglie ordinate di
   [GIN](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/config_GIN.yml)
   e [GraphSAGE](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/config_GraphSAGE.yml).
   Verificare tutte le combinazioni contro i due YAML e gli split 486/54/60.
   L'[Appendice C](https://arxiv.org/pdf/2006.05205) indica 72, ma GIN ne ha 128
   nel codice. Per quattro serie su 10 fold risultano 4.000 selezioni e 120
   training finali. Le baseline pubblicate vengono da Errica et al. Ripeterle
   localmente è un controllo del progetto. Dichiarare i seed scelti localmente.
2. **Allineare il training.** Riprodurre il sampler di Errica, il dropout
   iniziale di GIN anche in eval e l'ordine del wrapper. Per ogni candidato
   usare solo train e validation, 1000 epoche al massimo, patience 500 su
   accuracy o loss. A parità tenere l'ultima epoca. Nei soli tre training
   finali del vincitore eseguire il test prima della validation come nel fork.
   Conservare la misura dell'epoca scelta da validation, anche con dropout
   stocastico. Nessuna decisione basata sul test.
3. **Orchestrare.** Esporre CLI completa e filtri per modello, variante,
   fold e fase. Selezionare indipendentemente per fold e variante la massima
   validation accuracy, a parità l'ultima configurazione in ordine YAML.
   Registrare vincitore e nuovo addestramento da zero per ciascuno dei tre seed.
4. **Resume.** Tenere separati campagne e pilot. Verificare identità di
   impostazioni, codice, dati e split. Impedire avvii concorrenti sulla stessa
   campagna, saltare i run completi verificati e riprovare quelli mancanti
   o interrotti dal seed originale, conservando i tentativi. Mostrare conteggi,
   avanzamento e stima dei tempi. Supportare simulazione e ispezione senza training.
5. **Riepilogo.** Ricostruire il vincitore dalle sole selezioni, controllare
   omissioni, doppioni e configurazioni incoerenti. Media delle tre accuracy
   per fold, poi media e deviazione standard sulle dieci medie (ddof=0).
   Riportare FA meno base per fold e complessivo in punti percentuali.
6. **Verificare e documentare.** Test sintetici end-to-end con resume e
   interruzioni, controlli delle griglie, prova breve su ENZYMES senza test,
   costi CPU a 1 e 4 thread, aggiornamento README e schede Windows. Prima di
   una campagna lunga concordare il budget con Tommaso.

### Esito dei controlli · 22/12/2026

- [x] Confrontate in ordine tutte le 128 e 72 configurazioni con gli YAML del
  fork bfe83b4 e di Errica c524e97. Verificato un passo di Adam su un batch di
  training reale per ciascuna delle 400 combinazioni incluse le varianti.
- [x] `OMP_NUM_THREADS=1 python -m unittest discover -s tests -q` supera 29 test
  su CPU. In [test_campaign.py](tests/test_campaign.py) una simulazione conta
  i 4.120 training previsti e i 40 vincitori. Una seconda prova con piccoli
  grafi sintetici esegue davvero selezione, riaddestramenti e riepilogo.
- [x] Verificato SIGINT con
  `python campaign.py --model graphsage --variant base --fold 0 --selection-only --max-runs 1 --output-dir results/campaign-check`.
  Ripetendo il comando con `--resume`, il candidato 1 è ripartito dal seed 11
  e ha completato 1000 epoche in 52,410 s. Picco RSS 317,8 MiB. Selezionata
  l'epoca 773, accuracy di validation 62,96%. Nessuna valutazione sul test
  reale. Questa directory tecnica è separata dai risultati della campagna.
- [x] Pilot CPU da 6 epoche per ciascuna combinazione con 1 e 4 thread.
  Mediane in secondi delle epoche 2–6 sotto. Il confronto dipende dalla macchina.

| Thread | GIN base | GIN +FA | GraphSAGE base | GraphSAGE +FA | RSS processo MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0,079 | 0,120 | 0,051 | 0,094 | 322,7 |
| 4 | 0,082 | 0,107 | 0,044 | 0,063 | 323,3 |

Comando per ripetere il controllo sostituendo 1 con 4 alla seconda esecuzione

```bash
python train.py --threads 1 --device cpu --epochs 6 --output-dir results/thread-check
```

**Stima di scenario.** Se ogni candidato costasse come il pilot della stessa
variante e durasse 1000 epoche, i soli cicli di training e validation
richiederebbero circa 103 h con 1 thread o 91 h con 4. La griglia cambia
profondità, ampiezza, batch e aggregatore. Restano fuori il costo del test
finale per epoca, il registro e i checkpoint. L'early stopping può accorciare
i run. Queste cifre non sono limiti garantiti.

- [ ] Concordare budget, dispositivo e thread prima di avviare la campagna
  descritta nel [README](README.md#campagna-enzymes). Provare CUDA se disponibile.
- [ ] Dopo la campagna verificare gli output dei dieci fold e confrontarli con
  la Tabella 2. Riprovare i comandi in un ambiente pulito per la consegna.

## 5. Piano per il parallelismo CPU · 22/12/2026

1. Confrontare lo stesso lavoro con 1, 2, 3, 4, 6 e 8 processi e 1, 2 o 4
   thread PyTorch per processo, entro le 20 CPU logiche di WSL. Misurare il
   tempo trascorso per il gruppo di run dopo il riscaldamento. Tenere separati
   costo di avvio e velocità a regime. Usare soltanto training e validation.
2. Confrontare le alternative. Aumentare i thread interni ha già mostrato
   rendimenti decrescenti. I thread Python condividerebbero generatori globali
   e handler. Suddividere un mini-batch cambierebbe le statistiche di BatchNorm.
   Preferire processi persistenti per training indipendenti. Distribuire i
   candidati anche quando si lavora su un solo fold. Evitare più training sulla
   stessa GPU. Lasciare disponibile l'esecuzione sequenziale.
3. Tenere nel coordinatore il lock, il caricamento del dataset, la gestione
   del budget di nuovi run, i vincitori e i passaggi tra fasi. Ogni processo
   riparte dal seed di ogni singolo training. Isolare i percorsi dei tentativi,
   identificare le righe della CLI e proteggere gli indici CSV condivisi.
4. Verificare che Ctrl+C ed eccezioni fermino la coda, che il resume funzioni
   anche variando il numero di processi e che continui a rilevare configurazioni
   incompatibili. Conservare il controllo dei thread per processo. Controllare
   la compatibilità con il manifest sequenziale già presente.
5. Confrontare a tolleranza zero metriche numeriche, checkpoint, scelta del
   vincitore e riepiloghi prima e dopo, a parità di thread e ambiente. Provare
   anche un caso con dropout, un'interruzione reale e run falliti. Documentare
   comandi, tempi e limiti. Nessuna campagna lunga durante queste prove.

### Esito delle prove di parallelismo

Prima prova esplorativa su quattro varianti, processi già avviati e senza
registri condivisi. Il vantaggio cresceva fino a 8 processi da un thread.
Abbiamo quindi misurato l'intera esecuzione su 24 training GIN base, candidati
1–24, fold 0, seed 11, 6 epoche ciascuno, senza test. Il tempo in secondi
include avvio, training, validation, checkpoint, log e registri. La verifica
dei risultati è successiva. Un passaggio per combinazione.

| Processi | 1 thread ciascuno | 2 thread ciascuno | 4 thread ciascuno |
| ---: | ---: | ---: | ---: |
| 1 | 19,53 | 22,32 | 18,75 |
| 2 | — | — | 15,20 |
| 3 | — | — | 13,00 |
| 4 | 9,85 | 10,87 | 11,99 |
| 6 | 9,49 | 10,60 | — |
| 8 | 10,00 | 11,18 | — |
| 12 | 11,18 | — | — |

```bash
python benchmark_parallel.py
python benchmark_parallel.py --workers 1 4 6 8 --threads 2
python benchmark_parallel.py --workers 1 2 3 4 --threads 4
OMP_NUM_THREADS=1 python -m unittest discover -s tests -q
```

Il tempo più breve osservato corrisponde a **6 processi da 1 thread**.
I tempi con 4, 6 e 8 sono vicini. A 6 processi il picco RSS individuale
massimo è 339,2 MiB. La somma dei picchi individuali non misura il consumo
simultaneo. Non estrapolare il fattore di velocità a tutti i 4.120 training.
Per preservare i risultati di un run esistente mantenere i suoi thread.

- [x] Confronto di 240 training paralleli con 72 riferimenti sequenziali nelle
  tre serie. Stesse metriche esclusi i tempi e checkpoint uguali con tolleranza
  zero all'interno di ogni serie. Il registro globale contiene ogni tentativo
  una volta. I risultati tecnici sono sotto `results/parallel-benchmark/`.
- [x] Confronto indipendente con il codice precedente, 12 training ENZYMES
  di 4 epoche per ciascuno dei tre valori di thread. GIN candidati 1, 18, 65
  e GraphSAGE 3, 11, 36, entrambi base e FA. Tutti i 36 checkpoint e le 144
  righe di metriche coincidono, eccetto i tempi. Vedi `results/parallel-reference-t*`
  e `results/parallel-verified-t*`.
- [x] 33 test CPU superati. Riepilogo sintetico e stati di modello, Adam e
  scheduler identici dopo cambi di numero di processi. Verificata propagazione
  di un'eccezione. In una copia temporanea di `results/campaign-check` il
  resume ha saltato il candidato 1 già completo. SIGINT ha lasciato i candidati
  2–4 interrotti con checkpoint leggibili e nessun nuovo run avviato.

### Pulizia delle prove tecniche · 22/12/2026

I percorsi storici delle prove su logging, shuffle, thread e parallelismo sono
ora interni a `results/verifiche-cpu-20261222.zip`, relativi a `results/`.
L'archivio locale conserva configurazioni, log, tempi e metriche. I 458 checkpoint
delle verifiche concluse sono stati eliminati. Il pilot originale e
`results/campaign-check` restano disponibili con i rispettivi checkpoint.
Il registro CSV è stato rigenerato. La campagna definitiva deve usare una
directory distinta da queste prove.

## 6. Piano di ricostruzione degli operatori PyG 1.4.2 · 23 dicembre 2026

Obiettivo della nota Windows 12. Riprodurre il calcolo di GraphSAGE e GIN
su grafi omogenei ENZYMES con PyTorch corrente, mantenendo la modalità
moderna predefinita e preservando i run già completati.

- [x] Fissare i riferimenti per loop, inizializzazione, aggregazioni,
  pooling e backward dei massimi. Salvare un riferimento numerico moderno.
- [x] Implementare operatori separati per la semantica 1.4.2. Condividere
  il generatore FA, l'architettura dei classificatori e il protocollo.
- [x] Collegare la scelta a pilot, campagne, processi, log, checkpoint e
  riepiloghi. Separare le directory e rifiutare resume fra modalità.
- [x] Confrontare valori e gradienti con le formule e con il codice storico
  su grafi sintetici, inclusi isolati, pareggi, self-loop e batch diversi.
- [x] Verificare su CPU la griglia, il pilot breve su ENZYMES, i costi, lo
  stop, la ripresa parallela e la compatibilità moderna a parità di ambiente.
- [x] Aggiornare README, note Windows e registro con comandi, limiti ed esiti.
  Nessuna campagna lunga senza budget concordato.

### Risultati delle verifiche CPU

- [Operatori e comandi di verifica](README.md#operatori-pyg-142).
  La modalità storica ricostruisce i layer del tag 1.4.2 per ENZYMES,
  con pareggi dei massimi secondo torch_scatter 2.0.4 su CPU.
- 40 test superati. Confronti esatti con il riferimento su 400 combinazioni
  per batch sintetico e 400 sul training ENZYMES, in train ed eval.
  Su 18 combinazioni verificati anche due aggiornamenti di Adam consecutivi.
- Pilot storico, 3 epoche per modello e variante, 0,441–1,315 s per run,
  massimo RSS 323,9 MiB. Con 24 training GIN base da una sola epoca,
  9,36 s con un processo e 10,13 s con due. Parità numerica dei checkpoint.
  Le misure includono overhead e non dimensionano una campagna lunga.
- Due SIGINT controllati con due worker e resume. Conservati quattro tentativi
  interrotti. Chiusura, skip, selezione, assessment e riepilogo verificati anche
  con una campagna sintetica completa. Riletti 1.500 run moderni di logos e
  60 checkpoint. Ripresa verificata su copie di entrambe le vecchie revisioni.
- Log tecnici in `results/verifica-pyg142-20261223.zip`, esclusi dalla consegna.
  Nessuna campagna storica completa. CUDA non disponibile. Concordare il budget
  prima del confronto quantitativo. Nessuna modifica ai risultati originali.

## 7. Piano di diagnosi dei gradienti · 24 dicembre 2026

Domanda della nota Windows 12, sezione 13. Per GraphSAGE +FA pyg142,
fold 3, candidato 55, confrontare i due riaddestramenti deboli (seed 21 e
23) con il seed 22, che apprende e poi crolla. Stessa griglia e split,
nessuna modifica ai sorgenti della campagna né uso delle etichette di test.

- [x] Verificare hash e ripetibilità numerica su una prova breve. Confrontare
  log e checkpoint di logos. Se divergono, separare le osservazioni locali.
- [x] Registrare per batch norme L2 dei gradienti per layer e complessive prima
  di Adam, spostamento dei pesi dopo il passo, attivazioni, ReLU e loss.
- [x] Misurare sui checkpoint originali a pesi fissi l'effetto della scala
  della somma nell'ultimo layer FA. Non scegliere iperparametri.
- [x] Confrontare i seed nei transitori e a regime. Cercare valori non finiti,
  picchi, gradienti nulli, blocchi della ReLU e loro ordine nel tempo.
- [x] Controllare che la misura sia passiva. Salvare risultati, comandi,
  grafici, limiti e conclusioni nel README e negli appunti di studio.

### Esito della diagnosi

- Eseguiti `diagnose_gradients.py` e `summarize_gradients.py` con i comandi
  riportati nel README. Verificate tutte le 1.972 epoche, 31.552 batch e
  tre checkpoint, inclusi gli stati di Adam. Superati 44 test, compresi
  i quattro in `tests/test_gradients.py`.
- Nei seed 21 e 23, a fine training 463 e 461 grafi su 486 hanno tutte
  le 64 componenti a zero dopo la ReLU. Da questi grafi il gradiente
  raggiunge solo il bias finale. Il tetto di accuracy con le rappresentazioni
  finali congelate è 21,40% e 21,81%. Il seed 22 raggiunge il 100% e crolla
  dopo l'epoca 820. Finisce con 485 grafi a zero.
- I tre checkpoint scelti precedono il blocco. La sonda add/mean dimostra
  sensibilità alla scala, ma non stabilisce la causa della divergenza.
  La diagnosi riguarda solo il fold 3. Nessun aggiornamento alla campagna.
- Dati locali in `results/gradients/`, resoconto in `analisi.md` e grafico
  in `gradients.png`. Prossima prova proposta, dopo accordo sul budget,
  confrontare riaddestramenti appaiati variando solo la riduzione finale.

## 8. Piano degli esperimenti controllati · 24 dicembre 2026

**Domanda.** A parità di pesi iniziali, split e sequenza dei batch, quali
interventi evitano il blocco visto nella nota 13 e consentono di apprendere?
Esperimento esplorativo su ENZYMES, fold 3, GraphSAGE +FA pyg142, candidato
55 con seed 21, 22 e 23. I tre riaddestramenti per braccio partono da zero.
Le quattro condizioni sono fissate prima del pilot.

| Condizione | Ultima convoluzione | Gradiente passato ad Adam | Attivazione dopo fc1 |
|---|---|---|---|
| original | add | invariato | ReLU |
| mean | mean | invariato | ReLU |
| clip | add | norma L2 globale al massimo 1 | ReLU |
| leaky | add | invariato | LeakyReLU, pendenza negativa 0,01 |

La soglia 1 è una prova di clipping deciso rispetto alle norme iniziali
di migliaia osservate nella diagnosi. La pendenza 0,01 mantiene una derivata
piccola sul semiasse negativo. Entrambe sono scelte esplorative fisse.
Nessuna ricerca di soglie, nessun accesso al test per le metriche.

- [x] Isolare il codice dalla campagna. Mantenere primi due layer add,
  Adam a 0,001, batch 32, massimo 1000 epoche e patience 500. Checkpoint
  per validation accuracy con ultimo pareggio. Simulare lo shuffle del test.
- [x] Registrare per passo norme prima e dopo il clipping, aggiornamento,
  grafi senza preattivazioni positive e grafi realmente a zero dopo
  l'attivazione. Conservare log, impronte, tempi, memoria, best e ripresa.
- [x] Testare interventi, identità del controllo, pairing e ripresa.
  Fare un pilot dei 12 casi, misurare il costo e decidere dove eseguirli.
- [x] Confrontare i seed individualmente su accuracy di validation al
  checkpoint e andamento del training. Riportare massimo, ultime 50 epoche
  e finestre di pari durata. Verificare le repliche contro i log di logos.
- [x] Documentare comandi, dati, grafici e limiti. Nessuna modifica alle
  tabelle della campagna o ai risultati degli autori.

### Esito delle quattro condizioni

Pilot di sei epoche e successiva esecuzione completa in locale con
`ablation.py`, 12 processi CPU e un thread ciascuno. Riepilogo con
`summarize_ablation.py --verify-weights --verify-original results/graphsage-pyg142 --plot`.
9.490 epoche, 151.840 passi, circa 13 minuti, picco per processo 355 MiB.
Superati 50 test, inclusi i sei di `tests/test_ablation.py`. Verificati
i 12 checkpoint sulla validation e tutte le metriche dei tre controlli
contro logos. Confermate le misure dei 31.552 batch della diagnosi precedente.

| Condizione | Val. seed 21 | Val. seed 22 | Val. seed 23 | Val. media | Train medio ep. 453–502 | Train medio ultime 50 epoche |
|---|---:|---:|---:|---:|---:|---:|
| original | 25,93% | 72,22% | 24,07% | 40,74% | 43,47% | 19,41% |
| mean | 72,22% | 70,37% | 66,67% | 69,75% | 99,997% | 18,67% |
| clip | 24,07% | 29,63% | 18,52% | 24,07% | 18,38% | 18,36% |
| leaky | 68,52% | 70,37% | 64,81% | 67,90% | 62,90% | 86,64% |

La validation usa il checkpoint scelto per seed. Il training è online.
Con mean tutti raggiungono il 100% sul training ma poi crollano. La quota
di grafi a zero supera il 50% alle epoche 918, 686 e 782. LeakyReLU evita
il blocco nei tre run, pur mostrando oscillazioni. La soglia di clipping
provata peggiora i tre risultati di validation. Un solo fold scelto a
posteriori permette una diagnosi circoscritta. Nessuna valutazione di test.

Risultati locali in `results/ablation/`, dettaglio nella nota Windows 14.
Prossimo controllo proposto, previa definizione del budget, ripetere sul fold 7.

## 9. Estensione ai fold 7 e 9

Ripetere le quattro condizioni della sezione 8 senza modificare il candidato
55, i tre seed o le regole di arresto. Il fold 7 aveva lo stesso vincitore
55 del fold 3. Per il confronto scegliamo il fold 9 sulla base del training
storico del candidato selezionato, al 100% nelle ultime 50 epoche per i tre
seed. Quel candidato era il 57, con media in tutti i layer. Il nuovo controllo
55 sul fold 9 è quindi un riaddestramento, senza un log di assessment storico
direttamente confrontabile. Non si scelgono condizioni in base al test.

- [x] Selezione esplicita del fold, isolamento di log e checkpoint, pilot.
- [x] Esecuzione dei 24 run CPU. Verifica delle permutazioni, della ripresa,
  dei checkpoint su validation e dei controlli storici disponibili.
- [x] Confronto tra fold per seed e condizione, grafici e note di studio.

**Esito.** Eseguiti i pilot e i 24 training in locale, circa 24 minuti
complessivi per i due gruppi da 12 processi CPU. 18.302 epoche e 292.832
passi. I primi tre passaggi completi di ciascun run coincidono con i
rispettivi pilot. Superati 53 test, verificati i 24 checkpoint sulla
validation. Sul 7 coincidenza dei controlli storici per tutte le epoche
e per pesi e Adam al checkpoint. Sul 9 controllo indipendente con il
modello originale per le tre epoche del pilot, su tutti e tre i seed.

| Condizione | Val. fold 7 | Val. fold 9 | Train finale fold 7 | Train finale fold 9 |
|---|---:|---:|---:|---:|
| Originale | 50,00% | 37,65% | 18,79% | 17,88% |
| Media FA | 80,86% | 62,35% | 79,11% | 73,50% |
| Clipping 1 | 28,40% | 24,69% | 20,90% | 19,57% |
| LeakyReLU | 77,16% | 65,43% | 71,66% | 85,29% |

Medie sui tre seed. Validation al checkpoint scelto, training nelle
ultime 50 epoche. Sul fold 9 il candidato 57 storico aveva 65,43% di
validation media. È una configurazione distinta dalle quattro qui sopra.
I comandi nel README usano `--fold`. Risultati separati nelle directory
`results/ablation-fold-7` e `results/ablation-fold-9`. Analisi nella nota
Windows 15 e in `results/ablation-comparison/analisi.md`. Nessun nuovo
forward sul test. L'analisi resta esplorativa su fold scelti a posteriori.

## 10. Seed di selezione e ordine dei batch

**Risposta per l'orale.** Il seed di selezione stabilisce la sequenza di
estrazioni casuali usata per addestrare ogni candidato della griglia. Nel
nostro GraphSAGE su CPU influenza sia i parametri iniziali sia i grafi che
contribuiscono a ciascun aggiornamento. Il vincitore è scelto sulla validation.
Al riaddestramento trasferiamo soltanto gli iperparametri e ripartiamo con
pesi e Adam nuovi. Cambiare il seed durante la ricerca può così cambiare il
test finale anche lasciando fissi i tre seed dei riaddestramenti.

Reimpostare il medesimo seed a ogni candidato di una ricerca è una nostra
scelta di riproducibilità. Nel percorso di selezione del
[fork pubblico](https://github.com/tech-srl/bottleneck/blob/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison/evaluation/model_selection/HoldOutSelector.py)
non abbiamo trovato la stessa regola esplicita. I valori 11, 12, 13, 21, 22
e 23 sono quelli del progetto.

### Dal codice all'effetto osservabile

| Dove | Cosa succede | Conseguenza |
| --- | --- | --- |
| [Griglia](configs/benchmark.json) e [protocollo](protocol.py) | 72 candidati GraphSAGE, 10 fold predefiniti. Nella selezione originale il seed è 11. Le due repliche usano 12 e 13. | Il seed non estrae candidati, iperparametri o split. A parità esatta di accuracy di validation prevale l'ID più alto. |
| [train.run](train.py) | Ogni run reimposta `random.seed`, `np.random.seed` e `torch.manual_seed` prima di costruire il modello. | Riutilizzare un processo dopo un altro candidato non continua la sequenza casuale del candidato precedente. Nel caso qui studiato è decisivo il generatore CPU di PyTorch. |
| [SAGEConv142](models/pyg142.py) e [classificatore](models/graphsage.py) | Ogni convoluzione inizializza pesi e bias uniformemente in ±1/√d, con d canali in ingresso. Anche le due proiezioni lineari hanno parametri iniziali casuali. | Stesso seed e stessa sequenza di estrazioni danno lo stesso punto di partenza nell'ambiente controllato. Cambiare larghezza può spostare tutte le estrazioni successive. |
| [BenchmarkSampler](dataset.py) | Ogni iterazione genera una permutazione delle posizioni locali con `torch.randperm`. | L'appartenenza dei grafi agli insiemi è fissa. Cambiano l'ordine e la composizione dei batch di ciascuna epoca. |
| [training.fit](training.py) | In selezione passa da train a validation. Nei finali passa da train a test a validation. | Anche l'iterazione senza gradienti consuma numeri casuali. L'ordine dell'epoca seguente può cambiare senza che i pesi siano stati aggiornati in valutazione. |
| [GIN](models/gin.py) | Con probabilità positiva si aggiunge il dropout. Nel benchmark resta attivo in valutazione sul contributo iniziale. | Per studiare GIN a parità di tutto il resto va controllata anche la sequenza delle maschere. GraphSAGE qui è privo di dropout. |

In un passo di Adam il gradiente dipende dai parametri correnti e dal batch.
Il primo e il secondo momento accumulano informazioni dai passi precedenti.
Perciò lo stesso insieme di 486 grafi, diviso in 15 batch da 32 e uno da 6,
può produrre traiettorie diverse anche a parità di parametri iniziali. La
regola di early stopping resta la stessa. L'epoca scelta e la durata possono
cambiare. Il monitor è fissato dal candidato, il test non determina la scelta.

### Esempio verificabile, GraphSAGE +FA pyg142 sul fold 9

Il 55 ha tre strati da 64 canali, aggregazione per somma, learning rate 0,001
e monitor `val_acc`. I tre archivi di selezione riportano questi valori.

| Seed | Picco train su tutte le epoche | Validation del 55 | Vincitore |
| --- | ---: | ---: | ---: |
| 11 | 35,80% | 17/54 = 31,48% | 57 |
| 12 | 32,72% | 17/54 = 31,48% | 60 |
| 13 | 100,00% | 39/54 = 72,22% | 55 |

Fra 11 e 13 ci sono 22 risposte corrette in più sugli stessi 54 grafi. Le
tre prove cambiano contemporaneamente parametri e permutazioni. Nemmeno la
ricorrenza dei finali deboli del 55 con 21 e 23 nei fold 3, 7, 8 e 9 basta ad
attribuirne la causa ai soli pesi. Lo stesso seed può ripetere anche gli
indici locali, che su fold diversi individuano grafi diversi.

### Come distinguere i due fattori

Il [controllo breve](report/verifica_seed.py) ricostruisce tre stati iniziali
e tre sequenze di permutazioni. Fissa una copia dei parametri per riga e
l'ordine di ogni epoca per colonna. Un nuovo Adam parte senza momenti in
ogni cella. In tutte le celle usiamo lo stesso ordine di validation per
ciascuna epoca. [Comando e dati necessari](report/README.md#separare-pesi-iniziali-e-ordine-dei-batch).

| Loss di training all'epoca 2 | Ordine 11 | Ordine 12 | Ordine 13 |
| --- | ---: | ---: | ---: |
| Pesi 11 | 113,28 | 64,08 | 86,20 |
| Pesi 12 | 69,38 | 57,88 | 87,61 |
| Pesi 13 | 104,02 | 50,83 | 60,32 |

Lungo una riga cambia l'ordine dei batch. Lungo una colonna cambia
l'inizializzazione. Passando dall'ordine 11 al 13 la loss scende di 27,09
con i pesi 11 e sale di 18,22 con i pesi 12, prima dell'arrotondamento.
Questa è un'interazione nelle prime epoche. La loss qui è la media per
grafo durante gli aggiornamenti. Per spiegare i fallimenti servono le
traiettorie lunghe.

**Perché materializzare gli indici.** Il sampler del progetto chiama
`torch.randperm` senza generatore esplicito. Impostare solo il generatore
del loader lascerebbe la permutazione legata allo stato globale. In PyTorch
2.8 anche creare l'iteratore del loader consuma un'estrazione. Per il 55,
seed 11, la seconda epoca inizia dalle posizioni 24, 83, 54, 215. Saltando
la prima validation inizia da 373, 284, 312, 80. Nel controllo conserviamo
prima l'intera sequenza storica e poi la riproduciamo tramite `FixedSampler`.
La sottoclasse di `BenchmarkSampler` conserva inoltre il criterio di
arrotondamento del progetto in `training._run_epoch`. Per uno studio nuovo
si può invece passare un `torch.Generator` dedicato alla chiamata
`torch.randperm` del sampler. Ripartire da quel seed senza consumare le
estrazioni del modello cambierebbe la sequenza storica.

**Campagna completa.** [seed_study.py](seed_study.py) ha eseguito le nove
celle fino all'arresto con validation comune e senza test. Abbiamo confrontato
il picco di training nelle prime 500 epoche, la validation al checkpoint e
le curve di gradienti e attivazioni. Il [controllo locale](report/verifica_incrocio.py)
ricostruisce le statistiche e rivaluta i pesi salvati.

Riferimenti nel [report, sezioni 5.5–5.6 e 6.3, appendici G–I](report/report.pdf), nella
[documentazione di PyTorch 2.8](https://docs.pytorch.org/docs/2.8/notes/randomness.html),
nel [codice del DataLoader](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/data/dataloader.py#L697-L703)
e in [Dodge et al.](https://arxiv.org/abs/2002.06305) per il disegno sperimentale.

### Controlli nel codice della campagna

Il processo principale prepara prima di avviare i worker tre copie dei
parametri iniziali, tre tensori di training di forma `[1000, 486]` e un
solo tensore di validation di forma `[1000, 54]`. Ogni riga corrisponde
a un'epoca. I tensori degli indici sono interi a 64 bit, su CPU, senza
gradienti. Per riprodurre le colonne 12 e 13 bisogna consumare anche
le estrazioni di validation originali, prima di sostituirne l'ordine
con quello comune. In `controls.pt` restano solo i dati che servono per
l'incrocio. L'inizializzazione viene copiata nel modello di ciascuna cella
con `load_state_dict`. Ogni cella crea il proprio ottimizzatore.

Gli hook di `Trace` registrano il gradiente dopo il backward e prima
del passo di Adam. La misura `silent_pct` considera tutti i 486 grafi,
con i pesi incontrati nei rispettivi batch. Per confrontare a pesi fissi
le epoche successive, `probe_silent_pct` valuta anche i primi 32 grafi
della lista di training a fine epoca senza gradienti. Sono sempre gli
stessi grafi in tutte le celle. La sonda legge l'ingresso di `fc2` di
forma `[32, 64]`. Conta le righe con tutte e 64 le componenti nulle.
Questa misura sulla sonda descrive un sottoinsieme del training.

Oltre ai parametri, la ripresa carica i momenti di Adam, il miglior
checkpoint, le posizioni nei CSV e lo stato dei generatori. Se sono
concluse dieci epoche ripartiamo dalla riga di indice 10 dei tensori,
cioè l'undicesima epoca. Un riavvio dai soli pesi cambierebbe la storia
dell'ottimizzatore e l'early stopping. Vedi i [test sintetici](tests/test_seed_study.py)
e i [comandi](README.md#campagna-completa-per-separare-i-due-fattori).

### Risultati verificati dei nove training sul fold 9

**Cosa posso dire sulle 22 risposte in più?** La tabella riporta i conteggi
corretti sui medesimi 54 grafi al checkpoint scelto in ciascuna cella.

| Pesi iniziali | Ordine 11 | Ordine 12 | Ordine 13 |
| --- | ---: | ---: | ---: |
| 11 | 17 | 27 | 20 |
| 12 | 18 | 17 | 17 |
| 13 | 36 | 16 | 39 |

Se confronto solo gli angoli 11 e 13, passando da (11,11) a (13,13),
posso seguire due percorsi. Cambiando prima i pesi ottengo 17 → 36 → 39.
Cambiando prima l'ordine ottengo 17 → 20 → 39. In questo confronto,
19 risposte in più sono associate all'inizializzazione e tre all'ordine.
Sono differenze nette di conteggio. Le risposte corrette delle diverse
celle possono riguardare grafi diversi.

**Perché serve anche il 12?** Passare dall'ordine 11 al 12 con i pesi 11
migliora il risultato di 10 grafi. Con i pesi 13 si perdono invece 20 grafi.
La differenza fra gli effetti vale 30/54, cioè 55,56 punti. Si può avere un
effetto medio piccolo dell'ordine perché si compensano variazioni di segno
opposto. Nelle nove celle le quote di dispersione del picco di training
nelle prime 500 epoche sono 45,90% per i pesi, 6,94% per l'ordine e 47,16%
per l'interazione e il residuo. In validation sono 42,09%, 7,07% e 50,84%.
Con un'esecuzione per cella questi termini descrivono i casi osservati.
Il terzo termine include anche eventuali errori non separabili.

**Il gradiente si annulla prima del fallimento?** Con i pesi 13 le
permutazioni 11, 12 e 13 portano a superare per la prima volta il 50% di
grafi con vettore nullo alle epoche 477, 29 e 649. Già all'epoca 20 le
componenti attive su 64 sono in media 16,36, 8,14 e 19,24 rispettivamente.
Con l'ordine 12 i vettori interamente nulli compaiono solo all'epoca 26.
Con l'ordine 13 il training passa dal 100% all'epoca 643 al 42,18% alla
647, quando ancora nessun vettore è interamente nullo. La mediana delle
norme dei gradienti passa da 1,42 a 378,91 e torna a 7,00 alla 649. In
quest'ultima epoca il 90,74% dei grafi ha il vettore nullo.

Sui 92.352 batch, i 13.996 interamente nulli coincidono con quelli a
gradiente nullo per convoluzioni e primo strato lineare. Può ancora
ricevere segnale il bias di uscita. Ai nove checkpoint scelti nessuno
dei 486 grafi di training presenta il vettore nullo. Agli ultimi pesi ne
troviamo fra 458 e 486. Il collasso può ostacolare il recupero. Non basta
per spiegare la bassa qualità dei checkpoint salvati prima del collasso.

**Perché 960 epoche anziché 1.000?** I file confermano che l'ordine di
validation cambia il confronto fra due epoche con 39 risposte corrette.
Alle epoche 460 e 591 l'ordine storico 13 divide le risposte corrette
fra i due batch in 22+17 e 21+18. L'ordine comune 11 le divide in 23+16 e
24+15. A epoca fissata le 54 predizioni restano identiche, ma la percentuale
per batch in float32 porta a scegliere la 591 con il vecchio ordine e la
460 con quello comune. In quest'ultimo caso la pazienza si esaurisce a
460 + 500 = 960. Sulle tre diagonali coincidono tutti i 4.056 valori di
loss e accuracy di training delle 2.028 epoche comuni. Usare il numero di
risposte corrette per decidere i pareggi sarebbe un controllo distinto.

**Limite del risultato.** Il candidato 55 e il fold 9 sono stati scelti
dopo aver esaminato la selezione. Tutte le celle usano +FA. Per capire
se l'instabilità dipenda dalla connettività completa servirebbero confronti
a parità di pesi, ordini e iperparametri anche con la base e su fold
prefissati. Nessun grafo di test è stato valutato in questo esperimento.

## 11. Adam storico e moderno

**Domanda.** A parità di pesi iniziali, ordine e grafi, quanto cambiano
l'apprendimento e la validation se si cambia il calcolo del primo
momento di [Adam](https://arxiv.org/abs/1412.6980)? L'effetto osservato
con +FA si vede anche con la connettività di base?

### Che cosa cambia nel codice

[Adam in PyTorch 1.4.0](https://github.com/pytorch/pytorch/blob/v1.4.0/torch/optim/adam.py#L79-L98)
esegue `mul_` e poi `add_`. Nel percorso a singolo tensore di
[PyTorch 2.8.0](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/optim/adam.py#L418-L535)
si usa `lerp_`. In aritmetica esatta le due espressioni coincidono.

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
    =m_{t-1}+(1-\beta_1)(g_t-m_{t-1}).
$$

In float32 il prodotto intermedio nel primo caso viene arrotondato
prima della somma. Un controllo ripetibile su CPU consiste nell'eseguire
`python -m unittest discover -s tests -p test_adam_study.py`. Il test
a gradienti fissati controlla i due momenti e i pesi dopo ciascuno di 50
passi. I due metodi ricevono qui gli stessi gradienti. Nella campagna
ciascun modello calcola i propri, così una piccola differenza di pesi
può influenzare il gradiente successivo.

In [adam_study.py](adam_study.py), `HistoricalAdam` implementa il caso
denso con weight decay nullo. Il controllo moderno usa `torch.optim.Adam`
con `foreach=False` e `fused=False`. Entrambi usano PyTorch 2.8,
$\eta=10^{-3}$, $\beta_1=0{,}9$, $\beta_2=0{,}999$ ed
$\epsilon=10^{-8}$. Restano comuni il secondo momento, le correzioni
per il bias e la posizione di $\epsilon$.

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\qquad
\theta_t=\theta_{t-1}-
\frac{\eta}{1-\beta_1^t}\frac{m_t}{\sqrt{v_t}/\sqrt{1-\beta_2^t}+\epsilon}.
$$

I momenti sono tensori separati con la stessa forma, tipo e device del
parametro. L'aggiornamento avviene senza costruire un grafo di autograd.
La prova isola l'ordine delle operazioni nel primo momento. Una replica
dell'intero ambiente storico richiederebbe anche le vecchie librerie e
i rispettivi kernel.

### Quali osservazioni sono appaiate

Il candidato 55 e il fold 9 sono gli stessi della sezione 10. Usiamo
GraphSAGE `pyg142` con tre strati, larghezza 64, somma, batch da 32,
tre inizializzazioni e tre ordini di training, validation in ordine 11.
Entrambe le varianti ricevono gli stessi controlli. La validation sceglie
l'ultimo massimo, con patience 500 e limite di 1.000 epoche. Un modello
può fermarsi mentre il secondo continua. Escludiamo il test.

I nove vecchi +FA moderni hanno solo i pesi migliori e finali. Le norme
degli aggiornamenti da sole perdono la direzione. Per misurare la
separazione dei pesi rieseguiamo quei nove training, oltre ai 27 nuovi.
Dopo ogni passo comune registriamo

$$
D_t=\frac{\lVert\theta_t^{\mathrm{storico}}-\theta_t^{\mathrm{moderno}}\rVert_2}
{\lVert\theta_t^{\mathrm{moderno}}\rVert_2}.
$$

L'hook dopo `step` concatena i parametri staccati da autograd in un
vettore di lunghezza pari al loro numero totale di elementi. La
concatenazione alloca memoria propria. Con il solo `detach()` un
aggiornamento in-place potrebbe cambiare anche i valori già osservati.
Conserviamo al massimo un'epoca di copie per modello. Calcoliamo la
differenza in float32 come nella sonda iniziale e le norme in float64.
Se i due vettori fossero $(3,3)$ e $(3,4)$ avremmo $D_t=1/5$.
La serie si ferma all'ultimo passo eseguito da entrambi.

### Lettura dei risultati

La misura primaria è il picco di accuracy di training nelle prime 500
epoche comuni. Seguiamo anche validation al checkpoint, prima epoca
con almeno metà delle risposte corrette (vuota se mai raggiunta),
media delle ultime 50 epoche disponibili, gradienti e aggiornamenti.
La quota di vettori $h=0$ dopo la ReLU è misurata sui batch durante il
training e sui primi 32 grafi di training a pesi fissi a fine epoca.
Queste ultime due misure differiscono per campione e momento di osservazione.
Il picco sull'intero training e la media finale risentono di durate diverse.

Per ogni variante sottraiamo il valore moderno da quello storico entro
ciascuna delle nove celle. L'interazione è la differenza tra la media
di questi scarti per +FA e la corrispondente media per la base. Un valore
positivo indica un cambiamento più favorevole a +FA in media. Vanno letti
anche i singoli segni in `paired.csv`. Le celle condividono pesi o ordini
e usano un unico fold scelto dopo la diagnosi. Anche uno scarto grande
in questo studio resterebbe un risultato sul candidato 55. Per spiegare
l'intero divario della Tabella 2 servirebbero altri fold e una nuova
selezione degli iperparametri.

## 12. Estensione della Tabella 2 a NCI1

Il [piano NCI1](NCI1.md) documenta dati, test e misure dei pilot.
La scelta del dataset avviene negli stessi comandi di ENZYMES mediante
`--dataset NCI1`. I cambi alle dimensioni dipendono da `protocol.DATASETS`.
La griglia è unica e l'ordine dei candidati resta invariato. Il file
`configs/nci1.json` definisce le impronte dei dati, mentre i modelli
ricevono dimensione di ingresso 37 e due classi.

Il benchmark usa le stesse funzioni della campagna e separa le directory
per tentativo. Il manifest delle prove brevi include anche il modello,
così l'esecuzione di un benchmark non può essere ripresa per errore come
campagna ufficiale. Vedi i [comandi](README.md#esperimenti-su-nci1).

## 13. Registri delle campagne · 26 dicembre 2026

Ogni worker pubblica il proprio `summary.json` tramite sostituzione atomica.
Un lettore vede la versione precedente o quella nuova, entrambe complete.
I due `experiments.csv` sono indici rigenerabili. Ricostruirli all'inizio e
alla fine di tutti i 4.120 training di NCI1 richiederebbe 8.240 scansioni
del registro globale e altrettante delle rispettive directory locali.
Il lock serializza le scritture dello stesso CSV e può ritardare il ritorno
del worker alla coda.

`campaign.py` passa `defer_registry=True` sia ai processi sia all'esecuzione
seriale. `campaign_registries` in `experiment_log.py` usa un thread del
coordinatore, così i registri si aggiornano anche quando tutti i training
durano più di un minuto. L'attesa su `Event` termina dopo 60 secondi oppure
appena il coordinatore segnala la chiusura. Una scansione segue la precedente
senza sovrapporsi. Un controllo eseguito solo alla fine dei training lascerebbe
invisibili nel CSV i primi run lunghi fino al primo completamento.

Alla chiusura il coordinatore attende il pool, ferma il thread e lo attende
con `join`, poi ricostruisce i CSV sotto il lock della campagna. Questo ordine
include gli ultimi esiti anche dopo Ctrl+C o un errore gestito. Un arresto
forzato può impedire il passaggio finale. `--status` e `--resume` verificano
direttamente i file dei singoli run. Un errore di I/O del solo indice è
segnalato su stderr. Per rigenerarlo si usa `python experiment_log.py <cartella>`.

La [lista delle revisioni verificate](configs/registry_compatibility.json)
ordina le impronte complete dei sorgenti e permette la ripresa in avanti.
Per entrambi i dataset abbiamo verificato la ripresa da `df123fa` e
`d1e6392` con operatori moderni e storici. Restano i controlli su ambiente,
device, thread, operatori, dati e protocollo. Le [prove su NCI1](NCI1.md)
comprendono il confronto dei checkpoint e un'interruzione reale.

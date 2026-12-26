# NCI1 — piano di implementazione e protocollo

Obiettivo del 26 dicembre 2026. Ripetere su NCI1 il confronto di
[Alon e Yahav, Tabella 2](https://arxiv.org/pdf/2006.05205#page=7).
Le medie pubblicate sono 76,0 → 77,7% per GraphSAGE e 80,0 → 81,5% per GIN.
La valutazione di progetto confronterà le varianti a parità di split, griglia
e budget. Evitiamo di adattare la selezione alla distanza dai numeri pubblicati.

## Piano prima delle esecuzioni

1. **Dati.** Fissare con SHA-256 lo [ZIP TU](https://www.chrsmrrs.com/graphkerneldatasets/NCI1.zip)
   e i [dieci split di Errica](https://github.com/diningphil/gnn-comparison/blob/c524e97193e31195370efc2c3c344dd1d8f5c460/data_splits/CHEMICAL/NCI1_splits.json).
   Verificare contro i file originali ordine, nodi isolati, feature, classi,
   archi, copertura e disgiunzione degli indici. Preservare il caricamento ENZYMES.
2. **Modelli.** Parametrizzare le dimensioni in ingresso e uscita dei due
   classificatori in funzione del dataset. Verificare la connettività FA
   entro grafo e il batch finale da un solo grafo. Usare `pyg142` come
   riferimento sperimentale, con Adam nativo come per le campagne ENZYMES.
3. **Protocollo.** Estendere i comandi esistenti per pilot, benchmark,
   campagna, stato, ripresa e riepilogo. Separare le directory e verificare
   identità del dataset, sorgenti e split. Conservare log e checkpoint.
   Controllare le verifiche di ENZYMES prima e dopo l'estensione.
4. **Esperimenti brevi.** Eseguire i test di regressione, un pilot CPU di
   entrambi i modelli con e senza FA e una prova di parallelismo su NCI1.
   Rilevare tempi e RAM. Simulare la selezione, i finali e la ripresa su
   dati sintetici. Nessuna valutazione sul test NCI1 durante queste prove.
5. **Budget.** Misurare la scalabilità sulla macchina di training prima di
   concordare la campagna completa. Documentare i comandi ripetibili.

## Disegno della campagna completa

- Per ogni fold e variante, selezione indipendente sul training e sulla
  validation disponendo di tutti i candidati. Seed di selezione 11.
- Griglie del [fork degli autori](https://github.com/tech-srl/bottleneck/tree/bfe83b4a6dd7939ddb19cabea4f1e072f3c35432/gnn-comparison)
  ordinate come in `configs/benchmark.json`. Per GraphSAGE 72 candidati,
  per GIN 128. L'Appendice C generalizza il numero 72. Per GIN seguiamo
  il prodotto cartesiano del file YAML. Limite 1.000 epoche, patience 500.
- Il criterio del candidato sceglie il checkpoint, con ultimo pareggio.
  Vince il candidato con accuracy di validation più alta, poi l'ID più alto.
  Nei tre riaddestramenti da zero del vincitore (seed 21, 22, 23), il test
  viene misurato come nel fork. Nessuna misura di test guida la scelta.
  I seed sono convenzioni del progetto. `pyg142` ricostruisce operatori
  storici su PyTorch 2.8. Non garantisce l'identità delle build storiche.
- Totali per le due varianti su dieci fold, 1.500 training GraphSAGE e
  2.620 GIN. Prima media sui tre seed finali, poi media e deviazione
  standard della popolazione fra i dieci fold con uguale peso, anche se
  le dimensioni variano. Riportare anche gli scarti +FA meno base per fold.

## Struttura dei dati e dettagli per l'orale

La specifica [TU](https://chrsmrrs.github.io/datasets/docs/format/) usa file di testo
e indici globali dei nodi da 1. In entrambi i dataset `A` specifica gli archi,
`graph_indicator` associa ciascun nodo a un grafo, `node_labels` contiene il
tipo del nodo e `graph_labels` la classe di ciascun grafo. ENZYMES aggiunge
`node_attributes`. Le suddivisioni in train, validation e test provengono
da un JSON separato, con indici dei grafi da zero. Nessuno split è rigenerato.

| Proprietà verificata | ENZYMES | NCI1 |
| --- | ---: | ---: |
| Grafi | 600 | 4.110 |
| Classi | 6 | 2 |
| Nodi | 19.580 | 122.747 |
| Nodi isolati | 106 | 428 |
| Collegamenti non orientati | 37.282 | 132.753 |
| Righe del file degli archi | 74.564 | 265.506 |
| Tipi di nodo | 3 | 37 |
| Attributi aggiuntivi per nodo | 18 | 0 |
| Colonne di `x` | 21 | 37 |

Nel primo grafo di NCI1 troviamo 21 nodi e 42 archi orientati. Ogni riga
di `x` ha 37 colonne float32, tutte nulle salvo un 1 alla posizione
`tipo - 1`. Per il tipo 37 si accende la colonna 36. I target di NCI1 sono
già 0 e 1, con 2.053 e 2.057 esempi rispettivamente. Sottrarre uno anche
a questi target introdurrebbe la classe −1. PyG normalizza le classi con
l'indice nella sequenza dei valori distinti ordinati. ENZYMES passa da
1…6 a 0…5, NCI1 conserva 0 e 1. I modelli producono due logit per grafo e la
cross-entropy riceve `y` di tipo `torch.long`. Non si aggiunge una sigmoid.

In un batch con B grafi, N nodi ed E archi orientati, `x` ha forma [N, 37],
`edge_index` [2, E], `batch` [N] e `y` [B]. Gli indici sono interi a 64 bit.
Il loader prepara i tensori su CPU, il training sposta il batch intero sul
device scelto. Gli input non richiedono gradienti. Per ENZYMES, `torch.cat`
crea la copia con prima le tre colonne one-hot e poi gli attributi. NCI1 ha
già l'ordine del [loader di Errica](https://github.com/diningphil/gnn-comparison/blob/c524e97193e31195370efc2c3c344dd1d8f5c460/datasets/graph.py).
Si possono mantenere le viste della cache PyG evitando scritture in-place.
Rimuovere i nodi isolati cambierebbe il pooling e il numero di coppie FA.

| Fold | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| 0–2 | 3.328 | 370 | 412 |
| 3–6 | 3.329 | 370 | 411 |
| 7–9 | 3.330 | 370 | 410 |

Nei fold 3–6, 3.329 = 104 × 32 + 1 = 26 × 128 + 1. Con entrambe le taglie
di batch l'ultimo batch contiene un solo grafo. In GIN la BatchNorm lavora
sui nodi prima del pooling. Il grafo più piccolo ha tre nodi. Manteniamo il
batch finale e pesiamo l'accuracy per il numero effettivo di grafi. Usare
`drop_last=True` cambierebbe il campione e il numero di aggiornamenti.

## Verifiche svolte il 26 dicembre 2026

- Scaricati ZIP e JSON e controllate le impronte di `configs/nci1.json`.
  Il test `tests/test_nci1.py` confronta ogni grafo con i file TU. Come
  controllo separato abbiamo usato le funzioni del parser della revisione
  `c524e971` di Errica con NetworkX e PyG locali. `x`, `y` ed `edge_index`,
  compreso l'ordine degli archi, coincidono su tutti i 4.110 grafi NCI1 e
  sui 600 ENZYMES. Riferimenti al [parser](https://github.com/diningphil/gnn-comparison/blob/c524e97193e31195370efc2c3c344dd1d8f5c460/datasets/tu_utils.py)
  e alla [codifica one-hot](https://github.com/diningphil/gnn-comparison/blob/c524e97193e31195370efc2c3c344dd1d8f5c460/utils/utils.py).
- Pilot CPU, un thread, due epoche sul fold 3, `pyg142`. Durata complessiva
  12,47 secondi compreso l'avvio, massimo del processo 364,2 MiB.
  Media dei tempi per epoca di training e validation, 0,27 s per GraphSAGE
  base, 0,57 s per GraphSAGE +FA, 0,47 s per GIN base e 0,75 s per GIN +FA.
  Il pilot usa la configurazione didattica. Non è una selezione di candidati.
- Benchmark funzionale CPU locale sul fold 0, un'epoca per candidato e
  variante, 12 candidati GraphSAGE e 8 GIN. Con 2 e 4 processi i log
  numerici e gli stati dei checkpoint coincidono in tutti i 40 confronti.
  Massimi per processo 435,8 MiB per GraphSAGE e 472,0 MiB per GIN.
  Le misure includono costi iniziali e sono state eseguite durante altre
  verifiche. Non usarle per scegliere i worker sulla macchina remota.
- Campagna di prova separata con il limite di un'epoca impostato in memoria.
  Su NCI1 reale, fold 3, due candidati in parallelo e uno dopo la ripresa,
  per ciascuna delle quattro combinazioni. Verificati 12 run di selezione,
  senza test. I controlli dell'assessment e del riepilogo usano grafi sintetici.
- Regressione ENZYMES rispetto a `9998584` su CPU. Coincidono gli input,
  gli split e le griglie. Su un batch di otto grafi del training del fold 0
  con seed 11, coincidono logit, loss, gradienti, pesi e momenti dopo un passo
  per 200 configurazioni × 2 varianti × 2 semantiche. Verificati anche i
  registri delle campagne originali, le scelte di GraphSAGE e GIN e i controlli
  degli studi sui seed e su Adam. Le impronte di questa estensione riguardano
  solo ENZYMES. Riprese di studi diagnostici specifici con vincoli di
  identità integrale possono richiedere la revisione originale.
- 77 test superati con entrambi i dataset disponibili. I risultati locali
  delle prove restano fuori da Git. Nessuna campagna completa NCI1 avviata.
  I [comandi per ripetere le prove e pianificare la campagna](README.md#esperimenti-su-nci1)
  distinguono pilot, benchmark e training ufficiali.

### Verifica dell'aggiornamento periodico dei registri

Su NCI1 reale, fold 0, CPU, due processi e un thread per processo, abbiamo
confrontato la revisione `d1e6392` con il nuovo coordinatore. Per limitare
la prova abbiamo usato in memoria due candidati per modello e una sola
epoca, mantenendo gli ID della griglia. Nelle otto selezioni GraphSAGE e
GIN, base e +FA, coincidono le metriche esclusi i tempi e il contenuto dei
checkpoint a tolleranza zero. Il registro globale contiene tutti i 16
tentativi. Nessuna valutazione sul test.

In una seconda prova locale di GraphSAGE base, con la griglia completa e
`--fold 0 --selection-only --workers 2 --max-runs 2`, i registri locale
e globale indicavano entrambi i run in corso a 61,5 s dall'avvio della CLI.
Dopo Ctrl+C indicavano due interruzioni a 62,6 s. Sono rimasti i due
checkpoint e le 90 e 162 epoche nei rispettivi log. Il picco di RAM per
processo è stato 366,8 MiB. `--status` ha contato correttamente zero
selezioni concluse su 72. Queste prove verificano il salvataggio e la
ripresa. Il vantaggio temporale nella campagna lunga su logos resta da misurare.

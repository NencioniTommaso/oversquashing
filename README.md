# OverSquashing

Riproduzione parziale della Tabella 2 di [Alon e Yahav](https://arxiv.org/abs/2006.05205)
con GIN e GraphSAGE, ciascuna nella versione base e con ultimo layer fully adjacent (+FA).

**Stato iniziale.** Sono disponibili la configurazione di prova e i controlli degli indici
di un fold. Per completare i moduli segui [il piano di implementazione](IMPLEMENTAZIONE.md).
Training e riepilogo non sono ancora eseguibili.

## Ambiente e test

Da Ubuntu WSL, nella cartella del progetto, con Python 3.12.3.
Crea l'ambiente solo al primo utilizzo.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m unittest discover -s tests -v
```

I primi test usano solo la libreria standard. In VS Code seleziona
`.venv/bin/python` come interprete.

## Dipendenze per i prossimi passaggi

Comandi previsti per CPU, installazione ancora da provare.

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

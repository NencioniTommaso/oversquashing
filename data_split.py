"""Controlli sugli indici dei grafi, prima di costruire i DataLoader."""


def validate_split(train, validation, test, num_graphs):
    """Ogni indice deve comparire esattamente una volta nel fold."""
    if not train or not validation or not test:
        raise ValueError("Train, validation e test devono essere non vuoti.")

    indices = [*train, *validation, *test]
    if len(set(indices)) != len(indices):
        raise ValueError("Indici duplicati nello stesso insieme o tra insiemi diversi.")

    # Un indice fuori intervallo può nascondere un grafo mancante anche a parità di conteggio.
    if set(indices) != set(range(num_graphs)):
        raise ValueError("Lo split non copre esattamente gli indici del dataset.")

# Incremento 24: architettura di LSTM e GRU, A5 lettura bidirezionale

Le decisioni sono in [decisioni.md](decisioni.md), l'interruttore è `bidirectional` nelle
sezioni `models.lstm` e `models.gru` di [default.yaml](../configs/default.yaml). Il confronto usa
lo stesso script di A1, spiegato in [incremento-20-note.md](incremento-20-note.md). Il codice è
pronto e testato su dati finti; il confronto si fa sul Mac.

## Cosa c'è

- `src/forest/models/recurrent.py`: con `bidirectional: true` ogni strato legge i 60 giorni
  della finestra in avanti e all'indietro, con 64 unità per direzione: lo stato di ogni giorno
  affianca le due direzioni (128 numeri). La lettura all'indietro parte dall'ultimo giorno
  della finestra, quindi non vede nulla dopo il giorno della previsione.
- L'ultimo stato è lo stato in avanti dell'ultimo giorno affiancato allo stato all'indietro del
  primo giorno: le due letture complete della finestra. L'attenzione resta com'è, sugli stati
  delle due direzioni.
- I parametri degli strati ricorrenti e il tempo di addestramento circa raddoppiano.
- `bidirectional` e `residual` non si accendono insieme: è un errore di configurazione.
- Con `bidirectional: false`, il valore di sempre, la rete è identica a prima e cache e tuning
  restano validi.

## Sul Mac

```bash
cd ~/projects/forest
git checkout main && git pull
uv sync
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set bidirectional=true
caffeinate -i uv run python scripts/compare_variant.py --model gru --set bidirectional=true
```

Uno alla volta, e non insieme al tuning o a un altro confronto. Il riferimento è la
configurazione attuale con l'attenzione, già addestrata nel confronto di A1: restano 9 reti per
cella, ognuna circa il doppio di quelle di prima, quindi circa 6 volte una prova del tuning.

## Risultati

In `artifacts/variants/<modello>/summary_bidirectional-true.csv`: l'attuale e la variante, con
`ic_media`, `ic_dev_std`, `guadagno` e `vince`. Se vince, decidi tu se accendere
`bidirectional: true` in `default.yaml`.

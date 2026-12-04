# Incremento 23: architettura di LSTM e GRU, A4 collegamenti residui e normalizzazione

Le decisioni sono in [decisioni.md](decisioni.md), l'interruttore è `residual` nelle sezioni
`models.lstm` e `models.gru` di [default.yaml](../configs/default.yaml). Il confronto usa lo
stesso script di A1, spiegato in [incremento-20-note.md](incremento-20-note.md). Il codice è
pronto e testato su dati finti; il confronto si fa sul Mac.

## Cosa c'è

- `src/forest/models/recurrent.py`: con `residual: true` gli strati dopo il primo diventano
  strati separati. Ognuno riceve l'uscita dello strato prima (con il dropout della rete, 0,2,
  come oggi), somma quell'ingresso alla sua uscita e normalizza la somma (LayerNorm). Il primo
  strato resta com'è: riceve un solo numero al giorno e non si può sommare ai suoi 64 stati.
  Con 2 strati c'è un collegamento e 128 parametri in più, quelli della LayerNorm; con 3 strati
  i collegamenti sono due.
- Con un solo strato l'interruttore non ha effetto e non dà errore, così il tuning può provare
  anche 1 strato.
- Con `residual: false`, il valore di sempre, la rete è identica a prima e cache e tuning
  restano validi.

## Sul Mac

```bash
cd ~/projects/forest
git checkout main && git pull
uv sync
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set residual=true
caffeinate -i uv run python scripts/compare_variant.py --model gru --set residual=true
```

Uno alla volta, e non insieme al tuning o a un altro confronto. Il riferimento è la
configurazione attuale con l'attenzione, già addestrata nel confronto di A1: restano 9 reti per
cella, circa 3 volte una prova del tuning.

## Risultati

In `artifacts/variants/<modello>/summary_residual-true.csv`: l'attuale e la variante, con
`ic_media`, `ic_dev_std`, `guadagno` e `vince`. Se vince, decidi tu se accendere
`residual: true` in `default.yaml`.

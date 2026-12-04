# Incremento 22: architettura di LSTM e GRU, A2 testa più profonda

Le decisioni sono in [decisioni.md](decisioni.md), l'interruttore è `head_hidden` nelle sezioni
`models.lstm` e `models.gru` di [default.yaml](../configs/default.yaml). Il confronto usa lo
stesso script di A1, spiegato in [incremento-20-note.md](incremento-20-note.md). Il codice è
pronto e testato su dati finti; il confronto si fa sul Mac.

## Cosa c'è

- `src/forest/models/recurrent.py`: con `head_hidden: 64` l'uscita non è più un solo strato
  lineare. Lo stato letto dalla rete (con l'attenzione: ultimo stato e media pesata, 128
  numeri) passa per uno strato da 64 unità con ReLU, poi per il dropout della rete (0,2) e
  infine per lo strato d'uscita. Circa 8.200 parametri in più con 64 unità.
- Con `head_hidden: 0`, il valore di sempre, la rete è identica a prima e cache e tuning
  restano validi.

## Sul Mac

```bash
cd ~/projects/forest
git checkout main && git pull
uv sync
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set head_hidden=64
caffeinate -i uv run python scripts/compare_variant.py --model gru --set head_hidden=64
```

Uno alla volta, e non insieme al tuning o a un altro confronto. Il riferimento è la
configurazione attuale con l'attenzione, già addestrata nel confronto di A1: restano 9 reti per
cella, circa 3 volte una prova del tuning.

## Risultati

In `artifacts/variants/<modello>/summary_head-hidden-64.csv`: l'attuale e la variante, con
`ic_media`, `ic_dev_std`, `guadagno` e `vince`. Se vince, decidi tu se accendere
`head_hidden: 64` in `default.yaml`.

## Esito

Confronto sul Mac del 4 dicembre 2026, con l'attenzione accesa (IC medio a 5 giorni sui semi 42,
43 e 44; tra parentesi la deviazione tra i semi):

| Cella | Attuale | Testa da 64 | Guadagno |
|-------|---------|-------------|----------|
| LSTM | 0,0619 (0,0017) | 0,0451 (0,0110) | −0,0168 |
| GRU | 0,0631 (0,0025) | 0,0572 (0,0022) | −0,0059 |

La testa più profonda perde su entrambe le celle, oltre il rumore tra i semi, e rende l'LSTM
molto meno stabile. `head_hidden` resta 0 per LSTM e GRU; il codice resta, spento.

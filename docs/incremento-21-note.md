# Incremento 21: architettura di LSTM e GRU, A3 due orizzonti in una rete

Le decisioni sono in [decisioni.md](decisioni.md), l'interruttore è `joint_horizons` nelle
sezioni `models.lstm` e `models.gru` di [default.yaml](../configs/default.yaml). Il confronto
usa lo stesso script di A1, spiegato in [incremento-20-note.md](incremento-20-note.md). Il
codice è pronto e testato su dati finti; il confronto si fa sul Mac.

## Cosa c'è

- `src/forest/models/recurrent.py`: con `joint_horizons: true` la rete ha un'uscita per ogni
  orizzonte di `target.horizons_days` (1 e 5 giorni). Ogni obiettivo è standardizzato per conto
  suo, la perdita è la media delle due perdite Huber (cioè la somma con lo stesso peso) e lo
  stop anticipato guarda quella. Un campione serve se ha entrambi gli obiettivi.
- La rete di un fold si salva in `networks/` e l'altro orizzonte la riusa, come per TFT e
  DeepAR: `run_model.py` addestra una rete per fold invece di due. Un'esecuzione interrotta
  riprende anche le reti già salvate.
- `scripts/compare_variant.py --horizons 1 5`: il confronto su più orizzonti. La tabella ha una
  riga per variante e orizzonte e una colonna in più, `non_perde`: vero se la variante non
  perde più della deviazione tra i semi (la maggiore delle due). La variante addestra una rete
  per seme e anno e la usa per entrambi gli orizzonti.
- Con `joint_horizons: false`, il valore di sempre, la rete è identica a prima e cache e tuning
  restano validi.

## Quando si adotta

A3 serve soprattutto a dimezzare il tempo del Mac, quindi non deve vincere: basta che
`non_perde` sia vero su entrambi gli orizzonti.

## Sul Mac

```bash
cd ~/projects/forest
git checkout main && git pull
uv sync
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set joint_horizons=true --horizons 1 5
```

Non lanciarlo insieme al tuning o a un altro confronto: si dividerebbero la stessa GPU e la
stessa memoria.

**Durata.** Con l'attenzione accesa (dal 4 dicembre 2026) l'attuale è la rete con
l'attenzione e la variante è la stessa con i due orizzonti insieme. L'attuale a 5 giorni è già
salvata dal confronto di A1: restano 9 reti per l'attuale a 1 giorno e 9 per la variante, circa
6 volte una prova del tuning.

## Risultati

In `artifacts/variants/lstm/summary_joint-horizons-true.csv`: per ogni orizzonte l'attuale e la
variante, con `ic_media`, `ic_dev_std`, `guadagno`, `vince` e `non_perde`. Se `non_perde` è
vero su entrambi, decidi tu se accendere `joint_horizons: true` in `default.yaml`; poi si rifà
il walk-forward completo con `scripts/run_model.py`, in una cache separata.

## Esito

Confronto sul Mac del 4 dicembre 2026, con l'attenzione accesa (IC medio sui semi 42, 43 e 44;
tra parentesi la deviazione tra i semi):

| Cella | Orizzonte | Attuale | Due orizzonti | Guadagno | Non perde |
|-------|-----------|---------|---------------|----------|-----------|
| LSTM | 1 giorno | 0,0545 (0,0016) | 0,0547 (0,0024) | +0,0002 | sì |
| LSTM | 5 giorni | 0,0619 (0,0017) | 0,0551 (0,0020) | −0,0068 | no |
| GRU | 1 giorno | 0,0533 (0,0027) | 0,0546 (0,0031) | +0,0013 | sì |
| GRU | 5 giorni | 0,0631 (0,0025) | 0,0618 (0,0033) | −0,0013 | sì |

Su entrambe le celle la rete unica guadagna un poco a 1 giorno e perde a 5: la perdita comune
sposta la rete verso l'orizzonte breve. Per l'LSTM la perdita a 5 giorni supera il rumore tra i
semi, per il GRU no.

Su decisione dell'utente `joint_horizons` resta spenta per LSTM e GRU: il risparmio di tempo
riguarda solo il walk-forward completo, l'orizzonte a 5 giorni è quello che conta, e così LSTM e GRU
restano uguali tranne la cella. Il codice resta, spento, per eventuali prove future.

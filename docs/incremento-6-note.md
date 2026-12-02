# Incremento 6: GRU

Le decisioni sono in [decisioni.md](decisioni.md), i parametri nella sezione `models.gru` di
[default.yaml](../configs/default.yaml).

## Cosa c'è

Il GRU usa la stessa rete ricorrente e lo stesso addestramento dell'LSTM
(`src/forest/models/recurrent.py`, vedi [incremento-5-note.md](incremento-5-note.md)): cambia
solo la cella. Gli iperparametri sono gli stessi dell'LSTM, in una sezione propria della
configurazione, così il confronto tra i due misura solo la cella e i valori si possono cambiare
in seguito senza toccare l'LSTM.

- `configs/default.yaml`: sezione `models.gru`, con `device: null` (usa `compute.device`).
- `scripts/run_model.py`: accetta `--model gru`.
- `scripts/benchmark_device.py`: misura LSTM e GRU su CPU e MPS e controlla che MPS calcoli le
  stesse uscite e gli stessi gradienti della CPU.
- Test: quelli della rete ricorrente girano per entrambe le celle; `tests/test_models_gru.py`
  controlla configurazione, comando e misura.

## Il GRU sul Mac

In PyTorch l'LSTM ha un'implementazione dedicata per la GPU del Mac (`_lstm_mps`), il GRU no:
su MPS ogni passo dei 60 giorni diventa una serie di piccole operazioni separate. Per una rete
piccola come questa la CPU del M2 Pro può quindi essere più veloce della GPU. Non si può sapere
senza misurare sul Mac, per questo il primo comando è la misura:

```bash
cd ~/projects/forest
git pull
uv sync                                          # Python 3.11 e librerie da uv.lock
uv run python scripts/download_data.py           # solo se data/ non c'è ancora sul Mac
uv run python scripts/prepare_data.py            # solo se manca data/processed/dev.parquet
uv run python scripts/benchmark_device.py --cells gru   # pochi secondi, su dati finti
```

La misura stampa i campioni al secondo e i secondi per un'epoca da 100.000 campioni su ogni
device, lo scarto dalla CPU, e il device da scrivere in `models.gru.device`. Se MPS desse
risultati diversi dalla CPU compare un avviso e MPS non viene suggerito.

Poi una prova breve e il training completo:

```bash
uv run python scripts/run_model.py --model gru --years 2012 --windows expanding --horizons 1   # prova
caffeinate -i uv run python scripts/run_model.py --model gru   # tutto: 50 reti, riprende dalla cache
```

`caffeinate -i` impedisce al Mac di andare in stop mentre il comando gira (il coperchio va
lasciato aperto). Per confrontare i due device sull'anno di prova senza toccare la
configurazione c'è `--device cpu` o `--device mps`: ogni device ha la sua cache.

Se la misura mette il GRU sulla CPU e l'LSTM sulla GPU, i due training possono girare insieme in
due terminali. Conviene controllare con la prima epoca di ciascuno che non si rallentino a
vicenda, perché anche il training su GPU usa la CPU per guidarla.

I risultati vanno in `artifacts/backtests/gru/`, con gli stessi file dell'LSTM.

## Prova nel cloud

Nessun training sui dati reali. La misura su dati finti, su 4 CPU del cloud: GRU circa 3.700
campioni al secondo, LSTM circa 3.500, cioè circa 27 secondi per un'epoca da 100.000 campioni.

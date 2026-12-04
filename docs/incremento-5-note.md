# Incremento 5: LSTM

Le decisioni sono in [decisioni.md](decisioni.md), i parametri nella sezione `models.lstm` di
[default.yaml](../configs/default.yaml).

## Cosa c'è

- `src/forest/models/sequences.py` (solo numpy): rendimenti logaritmici, finestre di 60 giorni,
  obiettivo a h giorni, standardizzazione sul solo training.
- `src/forest/models/recurrent.py` (torch): la rete ricorrente globale e il forecaster con
  `fit`/`predict`. La cella è un parametro (`lstm` oggi, `gru` per l'incremento 6).
- `src/forest/backtest/evaluate.py`: per ogni finestra e orizzonte addestra un modello per anno
  di test, misura le previsioni e fa il backtest con costi e tasse.
- `walk_forward_predict` salva le previsioni di ogni anno in una cache: un'esecuzione interrotta
  riparte dall'anno successivo all'ultimo completato.
- `scripts/run_model.py`: il comando da lanciare.

## Addestramento sul Mac

```bash
cd ~/projects/forest
git pull
uv sync                                          # Python 3.12 e librerie da uv.lock
uv run python scripts/download_data.py           # solo se data/ non c'è ancora sul Mac
uv run python scripts/prepare_data.py
uv run python scripts/benchmark_device.py        # pochi secondi: LSTM più veloce su cpu o su mps?
uv run python scripts/run_model.py --model lstm --years 2012 --windows expanding --horizons 1   # prova
uv run python scripts/run_model.py --model lstm  # tutto: 2 finestre x 2 orizzonti x 13 anni = 50 reti
```

Il comando stampa l'andamento di ogni epoca. Se si interrompe, rilanciarlo riprende dalla cache
in `artifacts/models/lstm/`. Le finestre e gli orizzonti si possono lanciare anche in terminali
separati (`--windows rolling --horizons 5`), ma sullo stesso Mac di solito non conviene: si
dividono la stessa GPU e la stessa memoria.

Ottimizzazioni per il Mac (M2 Pro, 16 GB di memoria unificata):

- I campioni di ogni fold vanno sul device una volta sola e i batch si tagliano lì: niente
  copie a ogni passo. Anche per l'anno più grande sono circa 150 MB.
- Il device viene interrogato una volta per epoca invece che a ogni batch: su MPS ogni lettura
  di un numero aspetta che la GPU finisca il lavoro in coda.
- Validazione e previsioni restano sul device e in `inference_mode`; dopo ogni fold la memoria
  della GPU viene liberata.
- Expanding e rolling coincidono nel 2012: la rete si addestra una volta sola, quindi le reti
  sono 50 e non 52.
- Le reti ricorrenti piccole non sono sempre più veloci sulla GPU. `benchmark_device.py` misura
  CPU e MPS sulla tua macchina; si sceglie con `models.lstm.device` in configurazione oppure
  con `--device cpu|mps` da riga di comando. La cache è separata per device, perché i
  risultati su CPU e MPS differiscono di poco.

Nel cloud, su 4 CPU, un'epoca del 2012 (116.000 campioni) richiede circa 27 secondi; gli anni
successivi hanno fino a 5 volte più campioni.

I risultati finiscono in `artifacts/backtests/lstm/`: `lstm_trading_metrics.csv` e
`lstm_forecast_metrics.csv` con l'LSTM accanto alle strategie di riferimento,
`lstm_annual_returns.csv`, `lstm_equity.png`, `lstm_training_log.csv` (epoche e tempi per anno)
e le operazioni di ogni strategia. Ogni file comincia con il nome del modello.

## Prova nel cloud (solo 2012, expanding, orizzonte 1 giorno)

- Errore medio 1,90%, uguale al "prezzo invariato" nello stesso anno (1,90%).
- Accuratezza direzionale 50,6%, information coefficient 0,026 (positivo nel 58% dei giorni):
  un segnale debole nella classifica dei titoli.
- Ribilanciando ogni giorno la classifica cambia molto: rotazione di 233 volte il portafoglio
  in un anno, e commissioni e Tobin tax azzerano il capitale. Con l'orizzonte di 5 giorni la
  rotazione sarà più bassa; per l'orizzonte di 1 giorno potrebbe servire una regola che tenga un
  titolo finché resta, per esempio, tra i primi 20. È una decisione da prendere con i risultati
  completi.

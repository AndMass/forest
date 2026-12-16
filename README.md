# forest

Strumento di trading azionario su Borsa Italiana (Euronext Milan) basato su modelli predittivi.
Il progetto è riscritto da zero a piccoli incrementi: ogni incremento è una PR approvata prima di
passare al successivo. Le decisioni prese sono in [docs/decisioni.md](docs/decisioni.md), i
parametri in [configs/default.yaml](configs/default.yaml).

## Installazione

L'ambiente si gestisce con [uv](https://docs.astral.sh/uv/). uv usa Python 3.12 se è già installato
(per esempio con pyenv), altrimenti lo scarica da solo (fissato in `.python-version`: NeuralProphet
non supporta ancora la 3.13), e installa le versioni esatte delle librerie bloccate in `uv.lock`,
valide per Mac Apple Silicon e Linux.

```bash
brew install uv                       # una volta sola, oppure con l'installer di astral.sh
uv sync                               # crea .venv con Python 3.12 e tutte le librerie
uv run python scripts/check_env.py    # verifica librerie e acceleratore (MPS su Mac Apple Silicon)
uv run pytest
```

Le librerie sono in tre gruppi: `dev` (pytest, ruff), `models` (torch, lightning,
pytorch-forecasting, NeuralProphet, scikit-learn) e `analysis` (statsmodels, arch, per i test
statistici sulle serie). `uv sync` li installa tutti; senza i modelli:
`uv sync --no-group models`. `uv run` aggiorna l'ambiente se `uv.lock` è cambiato,
quindi non serve attivare la venv. Per aggiornare le librerie: `uv lock --upgrade`, poi i test.

## Dati

```bash
uv run python scripts/download_data.py           # scarica 20 anni da Yahoo e sigilla l'holdout
uv run python scripts/prepare_data.py --charts   # pulisce lo sviluppo e prepara i report
```

Il download mette la copia completa in `data/holdout/` (sigillata) e lascia in `data/raw/` solo
lo sviluppo. La preparazione scrive `data/processed/dev.parquet` e i report in
`artifacts/reports/data_preparation/`.

## Backtest

```bash
uv run python scripts/run_baselines.py           # strategie di riferimento sui dati di sviluppo
```

Scrive metriche, curve di valore, operazioni e grafico in `artifacts/backtests/baselines/`.

```bash
uv run python scripts/benchmark_device.py        # cpu o mps: dove LSTM e GRU si addestrano più in fretta
uv run python scripts/run_model.py --model lstm  # addestra walk-forward e fa il backtest del modello
uv run python scripts/run_model.py --model gru   # lo stesso per il GRU
uv run python scripts/benchmark_deepar.py        # cpu o mps per DeepAR, meno di un minuto
uv run python scripts/run_model.py --model deepar  # lo stesso per DeepAR
uv run python scripts/run_model.py --model neuralprophet  # NeuralProphet, su CPU
uv run python scripts/tune_model.py --model lstm  # ricerca degli iperparametri con Optuna (anche gru, neuralprophet, deepar e tft)
uv run python scripts/compare_variant.py --model lstm --set readout=attention  # variante di architettura
uv run python scripts/compare_variant.py --model lstm --set joint_horizons=true --horizons 5 10
uv run python scripts/compare_variant.py --model lstm --set head_hidden=64
uv run python scripts/compare_variant.py --model lstm --set residual=true
uv run python scripts/compare_variant.py --model lstm --set bidirectional=true
uv run python scripts/screen_features.py         # filtro rapido delle feature in ingresso, senza reti
uv run python scripts/compare_variant.py --model lstm --set "features=[volatility,momentum]"  # feature in ingresso
uv run python scripts/compare_variant.py --model lstm --set input_scale=window  # scala per titolo
uv run python scripts/compare_variant.py --model neuralprophet --set "features=[gap]"  # anche gli altri modelli
uv run python scripts/check_time_series.py      # riscrive le prove del documento sulle serie storiche
uv run python scripts/check_open_quality.py     # qualità delle aperture di Yahoo, gap e intraday
uv run python scripts/compare_variant.py --model lstm --set split_return=true  # notte e giorno al posto del rendimento
```

L'addestramento dei modelli si fa sul Mac: istruzioni in
[docs/incremento-5-note.md](docs/incremento-5-note.md) (LSTM),
[docs/incremento-6-note.md](docs/incremento-6-note.md) (GRU),
[docs/incremento-8-note.md](docs/incremento-8-note.md) (DeepAR) e
[docs/incremento-9-note.md](docs/incremento-9-note.md) (NeuralProphet). La ricerca degli
iperparametri è spiegata in [docs/incremento-19-note.md](docs/incremento-19-note.md), il confronto
delle varianti di architettura in [docs/incremento-20-note.md](docs/incremento-20-note.md),
[docs/incremento-21-note.md](docs/incremento-21-note.md),
[docs/incremento-22-note.md](docs/incremento-22-note.md),
[docs/incremento-23-note.md](docs/incremento-23-note.md) e
[docs/incremento-24-note.md](docs/incremento-24-note.md).
Gli schemi delle reti, con dimensioni e parametri, sono in
[docs/architetture.md](docs/architetture.md).
Le feature in ingresso oltre ai rendimenti e il loro filtro rapido sono spiegati in
[docs/incremento-27-note.md](docs/incremento-27-note.md); come LSTM e GRU le leggono, e le
ablazioni da lanciare, in [docs/incremento-29-note.md](docs/incremento-29-note.md); la selezione
propria di NeuralProphet in [docs/incremento-33-note.md](docs/incremento-33-note.md); come DeepAR
legge le feature in [docs/incremento-34-note.md](docs/incremento-34-note.md), come le legge il
TFT in [docs/incremento-35-note.md](docs/incremento-35-note.md).
Le proprietà statistiche dei nostri dati (stazionarietà, volatilità, code, notte e giorno,
dipendenza tra titoli), il confronto con la pipeline e le lacune trovate sono in
[docs/serie-storiche.md](docs/serie-storiche.md); ogni sezione finisce con le prove delle sue
affermazioni, che `scripts/check_time_series.py` ricalcola dai dati.
La qualità delle aperture di Yahoo e la prova dell'LSTM con il rendimento diviso tra notte (gap)
e giorno (intraday) sono in [docs/incremento-39-note.md](docs/incremento-39-note.md).

Le previsioni di ogni anno restano in `artifacts/models/`, così un'esecuzione interrotta riparte
da dove si era fermata. I risultati vanno in `artifacts/backtests/<modello>/`. Ogni file di
risultato di un modello comincia con il suo nome, per esempio `lstm_trading_metrics.csv` o
`gru_summary_residual-true.csv`.

```bash
uv run python scripts/run_combinations.py        # media, stacking e filtro BOCPD sulle previsioni salvate
```

Non addestra nulla e gira in pochi minuti sulla CPU; risultati in
`artifacts/backtests/combinations/`. Dettagli in
[docs/incremento-11-note.md](docs/incremento-11-note.md).
Le regole del backtest e i risultati sono in [docs/incremento-4-note.md](docs/incremento-4-note.md).

```bash
uv run python scripts/run_regime_filter.py       # regimi BOCPD e filtro sul momentum
```

Scrive regimi, periodi fuori mercato e confronto con e senza filtro in
`artifacts/backtests/regime_filter/`. Come funziona il filtro è spiegato in
[docs/incremento-10-note.md](docs/incremento-10-note.md).

```bash
uv run python scripts/run_allocation.py          # capitale ripartito con Markowitz, periodo di scelta
uv run python scripts/run_allocation.py --check  # solo la strategia scelta, periodo di verifica
```

Ogni sera la previsione a 1 giorno decide i pesi di Markowitz (al massimo metà del capitale su un
titolo); il portafoglio cambia solo se il guadagno previsto paga gli ordini. Tre profili di
commissioni, capitali da 1.000 e 10.000 €, accanto all'ETF FTSE MIB comprato e tenuto e alla top
10 attuale. Non addestra nulla; risultati in `artifacts/backtests/allocation/`. Dettagli in
[docs/incremento-30-note.md](docs/incremento-30-note.md).

## Trading giornaliero

```bash
uv run python scripts/live.py plan --date 2024-06-03   # proposta della sera: classifica e ordini
uv run python scripts/live.py confirm                  # mostra la proposta e chiede si/no
uv run python scripts/live.py send                     # invia gli ordini confermati
uv run python scripts/live.py replay --start 2022-01-03 --end 2024-12-18  # molti giorni di fila
uv run python scripts/live.py stop --reason "..."      # kill switch: annulla e blocca tutto
uv run python scripts/live.py check-directa            # legge il conto Directa da Darwin, senza ordini
```

Per ora c'è il broker simulato, sui dati di sviluppo, e la lettura del conto Directa da Darwin
([docs/incremento-15-note.md](docs/incremento-15-note.md)): nessun ordine verso Directa, niente
soldi veri, niente dati dal 2025. Registro degli ordini, proposte e log stanno in `~/forest-live`, fuori dal
repository. Flusso, limiti di sicurezza e kill switch sono spiegati in
[docs/incremento-14-note.md](docs/incremento-14-note.md). Si passa ai soldi veri solo dopo la
validazione sull'holdout e la conferma esplicita dell'utente. La strategia di prova è un ETF sul
FTSE MIB comprato e tenuto con 1.000 € ([docs/incremento-28-note.md](docs/incremento-28-note.md)).

## Struttura

```
configs/default.yaml   tutte le decisioni in un unico file
src/forest/            pacchetto Python
  config.py            caricamento e validazione della configurazione
  paths.py             cartelle di dati e risultati
  device.py            scelta dell'acceleratore (mps, cuda, cpu)
  data/                elenco titoli, download, controlli, holdout e pulizia
  backtest/            finestre walk-forward, portafoglio, tasse, metriche, strategie di riferimento
  models/              modelli di previsione (LSTM, GRU, TFT, DeepAR, NeuralProphet) e loro combinazioni
  regime/              BOCPD e filtro di regime sulle classifiche
  live/                pipeline giornaliera: proposte, conferma, limiti, registro, broker simulato
  reports/             grafici dai dati di sviluppo e dai backtest
scripts/               comandi da lanciare a mano
tests/                 test automatici (pytest)
docs/                  decisioni e report
data/                  dati scaricati, non versionati (holdout in data/holdout/)
artifacts/             modelli addestrati e risultati, non versionati
```

## Roadmap

| # | Incremento | Stato |
|---|------------|-------|
| 1 | Struttura del progetto | completato |
| 2 | Universo dei titoli e download OHLCV da Yahoo Finance | completato |
| 3 | Pulizia dei dati e separazione dell'holdout | completato |
| 4 | Motore di backtest (expanding e rolling) con strategie di riferimento | completato |
| 5 | LSTM | in revisione |
| 6 | GRU | in revisione |
| 7 | TFT (pytorch-forecasting) | in revisione |
| 8 | DeepAR (pytorch-forecasting) | in revisione |
| 9 | NeuralProphet | in revisione (codice pronto, addestramento sul Mac) |
| 10 | BOCPD come filtro di regime | |
| 11 | Combinazioni: media, stacking, filtro BOCPD | |
| 12 | Report dei risultati | |
| 13 | Validazione sull'holdout, solo dopo approvazione esplicita | |
| 14 | Pipeline giornaliera di trading in simulazione: proposte, conferma, limiti, kill switch, registro | completato |
| 15 | Directa in sola lettura (Darwin): conto, portafoglio, ordini, riconciliazione | completato |
| 16 | Ordini veri su Directa in modalità conferma, primo test con una sola azione | |
| 17 | Esecuzione automatica e avvio pianificato sul Mac | |
| 18 | Dopo il 13: dati di oggi e reti riaddestrate fino a oggi | |
| 19 | Ricerca degli iperparametri con Optuna: LSTM e GRU, poi NeuralProphet, TFT e DeepAR | completato: cambiano LSTM e DeepAR |
| 20 | Architettura di LSTM e GRU, A1: attenzione sulla finestra, confrontata con la rete attuale | completato: vince, accesa per LSTM e GRU |
| 21 | Architettura di LSTM e GRU, A3: due orizzonti in una rete | completato: non adottata, a 5 giorni perde |
| 22 | Architettura di LSTM e GRU, A2: testa più profonda | completato: non adottata, perde |
| 23 | Architettura di LSTM e GRU, A4: collegamenti residui e normalizzazione | completato: non adottata, non vince |
| 24 | Architettura di LSTM e GRU, A5: lettura bidirezionale | completato: non adottata, vince di poco solo sul GRU |
| 25 | Schemi delle architetture: LSTM e GRU | completato |
| 26 | Schemi delle architetture: TFT, DeepAR, NeuralProphet e vista d'insieme | completato |
| 27 | Feature in ingresso: libreria delle feature e filtro rapido senza reti | completato |
| 28 | Strategia di prova della pipeline: ETF FTSE MIB comprato e tenuto, capitale 1.000 € | completato |
| 29 | Feature in ingresso: LSTM e GRU a più canali e scala per titolo, con le ablazioni | completato: LSTM e GRU leggono anche il rendimento relativo |
| 30 | Allocazione tra i titoli previsti in rialzo: pesi di Markowitz, si cambia solo se conviene, tre profili di commissioni | completato: nessuna strategia batte gli stessi titoli a pesi uguali, le previsioni non pagano i costi |
| 31 | Stop loss obbligatorio ed eventuale take profit, con la sua intervista | |
| 32 | Modello del gap (apertura contro chiusura precedente), solo dopo l'ok a cambiare la regola "i modelli usano solo la chiusura" | |
| 33 | Feature in ingresso: selezione propria di NeuralProphet, con le feature come regressori ritardati | completato: NeuralProphet legge i prezzi del giorno e il rendimento relativo |
| 34 | Feature in ingresso: selezione propria di DeepAR | completato: DeepAR legge anche il rendimento del FTSE MIB |
| 35 | Feature in ingresso: selezione propria del TFT, con le feature nell'encoder e la scala per finestra | completato: nessuna feature vince, il TFT legge solo i rendimenti |
| 36 | Obiettivo dei modelli dall'apertura di domani, orizzonti 5 e 10: prima LSTM e GRU, poi DeepAR, TFT e NeuralProphet | in revisione |
| 37 | Basi delle serie storiche: teoria, verifiche sui dati di sviluppo, confronto con la pipeline e lacune | completato |
| 39 | Apertura negli ingressi: l'LSTM legge il gap della notte e l'intraday al posto del rendimento del giorno, con il controllo delle aperture di Yahoo | completato: non adottata, pareggia con l'LSTM attuale |

La versione precedente del prototipo resta consultabile nella storia git (commit `85c653e`).

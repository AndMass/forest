# Registro delle decisioni

Ogni decisione chiave viene confermata esplicitamente dall'utente prima di essere usata.
Stato: **confermata** oppure **da confermare** (proposta in attesa di risposta).

## Dati

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Fonte | Yahoo Finance (yfinance) | confermata |
| Titoli | Solo quelli quotati oggi. Il survivorship bias è accettato consapevolmente | confermata |
| Mercato | Euronext Milan, segmento STAR incluso, Euronext Growth Milan escluso | confermata |
| Liquidità minima | Controvalore mediano giornaliero di almeno 100.000 € | confermata |
| Storia | 20 anni, granularità giornaliera | confermata |
| Dati salvati | OHLCV completo, per usi futuri | confermata |
| Dati usati dai modelli | Solo la chiusura aggiustata per split e dividendi | confermata |

## Holdout

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Periodo | Dal 1° gennaio 2025 in poi | confermata |
| Separazione | Gap pari all'orizzonte più lungo (5 giorni) tra sviluppo e holdout | confermata |
| Accesso | Nessun modello legge l'holdout fino all'approvazione esplicita della validazione finale | confermata |

## Modelli

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Obiettivo | Prezzo di chiusura futuro (internamente su prezzi normalizzati, output in prezzo) | confermata |
| Orizzonti | Chiusura di domani (1 giorno) e tra 5 giorni, testati separatamente | confermata |
| Tipo | Modelli globali, addestrati su tutti i titoli insieme | confermata |
| Modelli | LSTM, GRU, TFT e DeepAR (da pytorch-forecasting), NeuralProphet | confermata |
| BOCPD | Solo come filtro di regime sugli altri modelli | confermata |
| Combinazioni | Media delle previsioni, stacking, filtro BOCPD | confermata |

## Backtest

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Strategia | Solo long, i 10 titoli con la previsione migliore | confermata |
| Ribilanciamento | A ogni orizzonte: giornaliero per 1 giorno, settimanale per 5 giorni | confermata |
| Finestre | Expanding e rolling a 5 anni, riaddestramento annuale | confermata |
| Metriche | Sharpe, CAGR, max drawdown, accuratezza direzionale, information coefficient | confermata |
| Commissioni | 1,9‰ per ordine, minimo 1,5 €, massimo 18 € | confermata |
| Tasse | 26% sulle plusvalenze realizzate | confermata |
| Minusvalenze | Compensabili entro 4 anni (zainetto fiscale) | confermata |
| Capitale iniziale | 10.000 € | confermata |
| Tobin tax | 0,2% su tutti gli acquisti (scelta prudenziale) | confermata |
| Benchmark | FTSE MIB e portafoglio equipesato | confermata |

## Calcolo e codice

| Decisione | Valore | Stato |
|-----------|--------|-------|
| Macchina | Mac M2 Pro, 16 GB di memoria unificata, accelerazione MPS | confermata |
| Linguaggio | Python 3.11, dati in Parquet, test con pytest | confermata |
| Processo | Una PR per incremento, approvata dall'utente | confermata |
| Vecchio codice | Eliminato, resta nella storia git | confermata |

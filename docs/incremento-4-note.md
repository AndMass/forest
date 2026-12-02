# Incremento 4: motore di backtest e strategie di riferimento

Le regole sono in [decisioni.md](decisioni.md), i parametri nelle sezioni `backtest` e `baselines`
di [default.yaml](../configs/default.yaml).

## Cosa c'è

- `src/forest/backtest/panel.py`: i dati di sviluppo come tabelle data × titolo (apertura,
  chiusura reale, chiusura aggiustata, dividendi, acquistabilità).
- `src/forest/backtest/folds.py`: le finestre walk-forward, un anno di test alla volta.
- `src/forest/backtest/portfolio.py`: il motore di portafoglio.
- `src/forest/backtest/taxes.py`: il 26% sulle plusvalenze con lo zainetto fiscale.
- `src/forest/backtest/metrics.py`: metriche di trading (CAGR, Sharpe, volatilità, perdita
  massima, rendimenti annui, costi, tasse, rotazione) e di previsione (errore medio, accuratezza
  direzionale, information coefficient).
- `src/forest/backtest/forecasters.py`: l'interfaccia che ogni modello implementerà (`fit` e
  `predict`), la previsione "prezzo invariato", il runner walk-forward e il controllo
  `check_no_lookahead`, che verifica che una previsione per il giorno t non cambi togliendo i
  dati successivi.
- `src/forest/backtest/baselines.py` e `scripts/run_baselines.py`: le strategie di riferimento
  e il loro report in `artifacts/backtests/baselines/`.

## Un giorno di backtest

1. I dividendi con data di stacco oggi vanno alle azioni possedute prima dell'apertura, al netto
   del 26%.
2. All'apertura si eseguono gli ordini decisi la sera prima: prima le vendite, poi gli acquisti
   in ordine di classifica con la liquidità disponibile. Una vendita senza prezzo di apertura
   (titolo sospeso) aspetta il giorno dopo.
3. Il portafoglio si valuta alla chiusura (per un titolo sospeso, l'ultima chiusura valida).
4. Nei giorni di ribilanciamento la strategia sceglie i 10 titoli acquistabili con il punteggio
   più alto. Escono quelli non più in classifica, entrano i nuovi con 1/10 del valore del
   portafoglio, calcolato sulla chiusura di oggi; gli altri non si toccano.

Commissioni, Tobin tax, tasse e zainetto seguono il registro delle decisioni. La Tobin tax non
entra nel costo fiscale, la commissione di acquisto sì.

## Finestre

Un fold per anno di test, dal 2012 al 2024, con 5 giorni di borsa di gap tra training,
validazione e test. Per il 2012: training dal 2 gennaio 2007 al 22 dicembre 2010, validazione
dal 3 gennaio al 22 dicembre 2011, test tutto il 2012. Con l'expanding il training parte sempre
dal 2007; con il rolling parte 5 anni prima dell'anno di test (2008 per il 2013, 2019 per il
2024). L'elenco completo è in `folds.csv`. Il modello si addestra vedendo i dati solo fino al
giorno prima del test.

## Risultati sui dati di sviluppo (2 gennaio 2012 - 18 dicembre 2024)

Capitale iniziale 10.000 €.

| Strategia | Valore finale | CAGR | Sharpe | Perdita massima | Rotazione annua | Commissioni + Tobin | Tasse pagate |
|-----------|--------------:|-----:|-------:|----------------:|----------------:|--------------------:|-------------:|
| FTSE MIB (indice, lordo) | 22.259 € | 6,4% | 0,39 | -41,5% | - | - | - |
| Equipesato (indice, lordo) | 36.075 € | 10,4% | 0,61 | -40,8% | - | - | - |
| Momentum, ogni giorno | 21.517 € | 6,1% | 0,37 | -57,0% | 13,1 | 17.349 € | 6.708 € |
| Momentum, ogni 5 giorni | 55.824 € | 14,2% | 0,68 | -47,3% | 5,2 | 11.721 € | 15.788 € |

Le tasse pagate sommano plusvalenze e dividendi. Il momentum ogni 5 giorni ha ancora 1.238 € di
tassa latente sulle posizioni aperte a fine periodo.

Rendimenti annui (%; il 2024 si ferma al 18 dicembre):

| Anno | FTSE MIB | Equipesato | Momentum 1 g | Momentum 5 g |
|------|---------:|-----------:|-------------:|-------------:|
| 2012 | 5,3 | 13,6 | 5,6 | 12,5 |
| 2013 | 16,6 | 42,4 | 52,3 | 53,2 |
| 2014 | 0,2 | -0,3 | -6,3 | 2,7 |
| 2015 | 12,7 | 23,4 | 24,9 | 20,2 |
| 2016 | -10,2 | -3,1 | -14,5 | -2,4 |
| 2017 | 13,6 | 28,2 | 33,5 | 49,1 |
| 2018 | -16,1 | -16,8 | -29,4 | -23,0 |
| 2019 | 28,3 | 31,7 | 22,6 | 49,7 |
| 2020 | -5,4 | -4,8 | -5,5 | 11,6 |
| 2021 | 23,0 | 37,4 | 35,8 | 27,3 |
| 2022 | -13,3 | -16,8 | -32,8 | -26,9 |
| 2023 | 28,0 | 15,0 | 17,2 | 28,3 |
| 2024 | 13,3 | 6,4 | 14,5 | 17,4 |

Previsione "prezzo invariato", sui titoli acquistabili: errore medio 1,53% a 1 giorno e 3,57% a
5 giorni (in log-rendimento). Accuratezza direzionale e information coefficient non sono definiti,
perché la previsione non indica né una direzione né una classifica. I numeri sono uguali con le
due finestre, come atteso: questa previsione non si addestra. Saranno il riferimento per l'errore
dei modelli.

## Da leggere con cautela

- **Costi.** Con 10.000 € i costi pesano molto: il momentum giornaliero paga 17.349 € di
  commissioni e Tobin tax in 13 anni, più del suo guadagno. Lo stesso segnale ribilanciato ogni
  5 giorni costa un terzo in meno e rende più del doppio. I modelli a 1 giorno dovranno avere
  previsioni molto stabili per non essere mangiati dai costi.
- **Survivorship bias.** Ci sono solo i titoli quotati oggi, quindi equipesato e momentum sono
  favoriti: i titoli falliti o tolti dal listino mancano.
- **FTSE MIB senza dividendi.** Yahoo ha solo l'indice di prezzo: un investimento reale
  nell'indice avrebbe reso in più circa il rendimento da dividendi.
- **Indici lordi.** FTSE MIB ed equipesato non pagano costi né tasse. L'equipesato con 10.000 €
  su oltre 100 titoli non sarebbe nemmeno replicabile. Il confronto alla pari per i modelli è il
  momentum.
- **Acquisti piccoli.** Quando la liquidità non basta per una quota intera, l'ultimo acquisto
  usa quella rimasta, a volte pochi euro (tra il 3 e il 4% degli acquisti è sotto 100 €, per circa 200 € di
  commissioni in tutto). Si può aggiungere una soglia minima per ordine, se serve.
- **Azioni intere su prezzi rettificati per gli split.** In alcuni periodi BMPS.MI, BES.MI e
  TFIN.MI hanno un prezzo rettificato superiore a 1/10 del portafoglio: la strategia li salta e
  prende il titolo successivo in classifica.

## Come si aggiunge un modello (incrementi 5-9)

1. Una classe con `fit(history, fold, horizon)` e `predict(history, dates, horizon)` che
   restituisce la chiusura aggiustata prevista.
2. `walk_forward_predict` la addestra su ogni fold e unisce le previsioni degli anni di test.
3. `expected_returns` trasforma le previsioni in punteggi, `simulate` li usa con
   `rebalance_dates(…, horizon)`; `forecast_metrics` misura l'errore.
4. Un test chiama `check_no_lookahead` sul modello addestrato.

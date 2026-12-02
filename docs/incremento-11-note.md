# Incremento 11: combinazioni dei modelli e filtro BOCPD

Le scelte sono in [decisioni.md](decisioni.md), i parametri nella sezione `combinations` di
[default.yaml](../configs/default.yaml). Il filtro BOCPD è quello dell'incremento 10
([incremento-10-note.md](incremento-10-note.md)), usato così com'è.

## Cosa c'è

- `src/forest/backtest/predictions.py`: rilegge le previsioni che `scripts/run_model.py` ha
  salvato in `artifacts/models/<modello>/<impostazioni>/h<orizzonte>/`, un file per anno di
  test. Se un modello ha più cartelle di impostazioni usa la più recente completa; se manca
  qualcosa si ferma e dice quali anni mancano e quale comando lanciare. Controlla anche che le
  date coincidano con i dati di sviluppo attuali.
- `src/forest/models/combinations.py`: media e stacking. Sono previsori come i modelli (`fit` e
  `predict`), quindi passano dallo stesso walk-forward e dallo stesso controllo
  `check_no_lookahead`.
- `src/forest/backtest/compare.py`: metriche di previsione e backtest di previsioni già
  calcolate, ognuna senza filtro e con ogni filtro di regime passato.
- `scripts/run_combinations.py`: mette insieme tutto e scrive i risultati.

## Media

Per ogni titolo e giorno si fa la media, a pesi uguali, dei rendimenti logaritmici previsti dai
modelli, log(prezzo previsto / chiusura aggiustata di oggi). Il risultato torna in prezzo:
equivale alla media geometrica dei prezzi previsti. Se anche un solo modello non ha una
previsione per quel titolo e quel giorno, la combinazione non ce l'ha.

## Stacking, senza leakage

Il meta-modello dà a ogni modello un peso non negativo, senza intercetta. I pesi si stimano con
i minimi quadrati sui rendimenti meno la media del giorno dei titoli acquistabili: la strategia
usa solo la classifica, quindi conta saper ordinare i titoli, non indovinare il mercato. Con
cinque modelli si provano tutti i sottoinsiemi e la soluzione è esatta. Bastano numpy e pochi
millisecondi.

Per l'anno di test Y:

1. le righe di addestramento sono le previsioni fuori campione degli anni di test precedenti,
   dal 2012 a Y-1. Ognuna viene dal modello addestrato per il suo anno, che quei giorni non li
   aveva visti;
2. ci si ferma alla fine della validazione di Y, cioè 5 giorni di borsa prima del primo giorno
   di test. L'obiettivo dell'ultima riga, a 1 o 5 giorni, cade quindi prima del test. Il
   meta-modello vede solo i dati fino al giorno prima del test, come i modelli;
3. si usano solo i titoli acquistabili in quel giorno;
4. i pesi restano fissi per tutto l'anno Y e si ristimano l'anno dopo.

Nel 2012 non ci sono anni precedenti, quindi lo stacking usa pesi uguali ed è identico alla
media. Pesi uguali si usano anche se nessun modello aiuta (tutti i pesi a zero). I test
verificano che cambiare previsioni e prezzi dopo la fine della validazione non cambi i pesi, e
che addestrare con dati dell'anno di test dia errore.

I pesi anno per anno sono in `combination_weights.csv`, con il numero di righe usate e il
periodo. Le righe della media hanno pesi uguali.

## Filtro BOCPD

Ogni modello singolo, la media e lo stacking si provano senza filtro e con il filtro BOCPD
(suffisso `_bocpd` nel nome della strategia), per entrambe le finestre e i due orizzonti: con
cinque modelli sono 28 backtest senza filtro e 28 con il filtro. Il filtro non cambia le
previsioni, solo i giorni in cui si sta sul mercato: quando scatta, la classifica di quel giorno
resta vuota e il motore vende tutto all'apertura successiva. I giorni di stress sono in
`bocpd_stress.csv`. Se il modulo `forest.regime` non c'è, lo script lo dice e prosegue senza
filtro.

## Come si lancia sul Mac

Non si addestra nulla: lo script legge le previsioni salvate e gira sulla CPU, in pochi minuti
(il tempo va quasi tutto nei backtest). Prima servono le previsioni dei modelli:

```bash
uv run python scripts/run_model.py --model lstm      # se non l'hai già fatto
uv run python scripts/run_model.py --model gru
uv run python scripts/run_combinations.py --models lstm gru   # finché gli altri modelli non sono pronti
uv run python scripts/run_combinations.py                     # con tutti e cinque i modelli
```

Altre opzioni: `--windows expanding`, `--horizons 5`, `--no-regime-filter` e
`--settings lstm=artifacts/models/lstm/<cartella>` per scegliere a mano quale esecuzione di un
modello usare.

Risultati in `artifacts/backtests/combinations/`: `trading_metrics.csv` e
`forecast_metrics.csv` (con le strategie e la previsione di riferimento), `equity.csv`,
`annual_returns.csv`, `combination_weights.csv`, `sources.json` (quale cartella di previsioni è
stata usata per ogni modello), le operazioni di ogni strategia e un grafico per finestra e
orizzonte (`equity_<finestra>_h<orizzonte>.png`) con media, stacking, le loro versioni con il
filtro e i riferimenti.

## Da leggere con cautela

- **Scala delle previsioni nella media.** La media somma rendimenti previsti: nella classifica
  pesa di più il modello che prevede movimenti più ampi, anche se non è il più bravo. Lo
  stacking corregge la scala, perché il peso di un modello cresce se le sue previsioni sono
  piccole ma informative.
- **Primi anni dello stacking.** Nel 2013 i pesi si stimano su un solo anno, quindi sono
  rumorosi. Diventano più stabili con gli anni.
- **Tanti confronti sugli stessi anni.** Sono 56 strategie sugli stessi 13 anni: la migliore
  sembrerà migliore di quanto è. La verifica onesta resta l'holdout (incremento 13).
- **Survivorship bias e costi** valgono come per i modelli singoli
  ([incremento-4-note.md](incremento-4-note.md)).

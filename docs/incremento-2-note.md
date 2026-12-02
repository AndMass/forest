# Incremento 2: stato del lavoro (bozza)

Codice scritto nel cloud il 2 dicembre 2026 e passato a VS Code sul Mac per continuare.

## Cosa c'è

- `src/forest/data/universe.py`: scarica da Euronext l'elenco dei titoli quotati oggi su
  Euronext Milan (codice MTAA, STAR incluso). Scarta i warrant (nome che inizia con "W "),
  tiene le azioni di risparmio (RSP).
- `src/forest/data/yahoo.py`: scarica da Yahoo OHLCV non aggiustato, chiusura aggiustata,
  dividendi e split, in formato lungo (una riga per data e ticker). Ticker = simbolo + ".MI";
  se Yahoo non trova dati, cerca il ticker per ISIN.
- `src/forest/data/quality.py`: controlli per ticker (copertura, buchi, duplicati, prezzi
  non validi, salti oltre il 40%, sospensioni = almeno 20 giorni di fila a volume zero).
- `src/forest/data/pipeline.py` e `scripts/download_data.py`: tutto in sequenza, con output in
  `data/raw/` (universe.csv, ohlcv.parquet, benchmark.parquet, quality.csv,
  download_report.json).
- `configs/default.yaml`: aggiunto il benchmark `FTSEMIB.MI`.
- `.gitignore`: `data/` ora è ancorato alla radice, altrimenti ignorava anche `src/forest/data/`.

## Risultato del primo download (dati fino al 1° dicembre 2026, 46 secondi)

- 200 strumenti nell'elenco Euronext Milan, 199 con dati. L'unico mancante era un warrant
  (DEX29), ora escluso dall'elenco.
- 114 titoli hanno tutti i 20 anni di storia, 17 ne hanno meno di 5.
- 36 titoli hanno salti giornalieri oltre il 40%. Alcuni sono raggruppamenti di azioni che
  Yahoo non ha rettificato: per esempio OPS.MI passa da 0,0011 a 0,275 € il 1° febbraio 2024
  (rapporto 1:250). L'opzione `repair=True` di yfinance corregge solo questo caso, non gli altri.
- 15 titoli hanno periodi di sospensione (per esempio BMPS nel 2016-2017, OLI.MI per anni).
  Yahoo riempie i giorni senza scambi con la chiusura precedente e volume zero.

## Cosa manca

1. Test automatici per `forest.data` (parsing dell'elenco con `tests/fixtures/`, conversione
   in formato lungo, controlli di qualità su dati sintetici), senza chiamate di rete.
2. Rilanciare `python scripts/download_data.py` e rileggere `data/raw/quality.csv`.
3. Aprire la PR dell'incremento 2.

Le regole per trattare salti e sospensioni sono una decisione da confermare nell'incremento 3
(pulizia dei dati), prima di separare l'holdout.

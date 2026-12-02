# Incremento 2: stato del lavoro

Codice scritto nel cloud il 2 dicembre 2026, poi completato sul Mac (test e secondo download).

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

## Test

45 test nuovi su `forest.data` (57 in tutto), nessuno fa chiamate di rete: Euronext e Yahoo
sono sostituiti con dati finti.

- `tests/test_universe.py`: parsing dell'elenco con `tests/fixtures/` (righe di metadati, BOM,
  warrant scartati, RSP tenute, altre valute, ISIN doppi, formato inatteso).
- `tests/test_yahoo.py`: conversione in formato lungo, date senza fuso orario, giorni senza
  prezzi, download a blocchi con nuovi tentativi, ricerca per ISIN solo quando serve.
- `tests/test_quality.py`: ogni controllo su dati sintetici, comprese le soglie (salto appena
  sotto il 40%, 19 contro 20 giorni a volume zero) e un raggruppamento 1:250 come OPS.MI.
- `tests/test_pipeline.py`: `run_download` completo in una cartella temporanea, con i file
  scritti, il riepilogo e il calendario di riserva quando manca il benchmark.

## Secondo download (dati fino al 1° dicembre 2026, circa 1 minuto)

Stessi numeri del primo: 199 titoli, tutti con dati (nessuno trovato solo per ISIN),
796.131 righe; 114 titoli con 20 anni di storia, 17 con meno di 5; 36 con salti oltre il 40%,
15 con sospensioni. Un solo titolo ha meno di un anno di storia (OROX.MI). Nessun buco oltre
il 5% dei giorni (massimo 4,26%), nessuna data doppia, nessun prezzo nullo, negativo o con
massimo sotto il minimo.

Se la variabile d'ambiente `SSL_CERT_FILE` punta a un file con il solo certificato di un proxy,
yfinance (che usa curl_cffi) non riesce a verificare il certificato di Yahoo: lo script finisce
senza errori ma con 0 righe. Euronext non ne risente perché passa da `requests`. In quel caso:
`env -u SSL_CERT_FILE uv run python scripts/download_data.py`.

## Da decidere nell'incremento 3

Le regole per trattare salti e sospensioni sono una decisione da confermare nell'incremento 3
(pulizia dei dati), prima di separare l'holdout.

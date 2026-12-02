# Incremento 3: pulizia dei dati e separazione dell'holdout

Le regole sono in [decisioni.md](decisioni.md), i parametri nelle sezioni `holdout`, `cleaning` e
`eligibility` di [default.yaml](../configs/default.yaml).

## Cosa c'è

- `src/forest/data/holdout.py`: calcolo della fine dello sviluppo sul calendario di borsa, sigillo
  dell'holdout (`seal_holdout`), lettura solo con sblocco (`load_holdout`) e controllo che una
  tabella di sviluppo non superi il limite (`assert_development_only`).
- `src/forest/data/cleaning.py`: le regole di pulizia, una funzione per regola.
- `src/forest/data/prepare.py` e `scripts/prepare_data.py`: sigillo, pulizia, file di sviluppo
  e report. `load_development` è il punto da cui il codice dei modelli e del backtest leggerà i dati.
- `src/forest/reports/jumps.py`: grafico dei salti tenuti, per il controllo a occhio.
- `scripts/download_data.py` sigilla l'holdout subito dopo il download.

Il sigillo è idempotente: rilanciare la preparazione non tocca la copia completa. Solo un nuovo
download, che arriva oltre il 1° gennaio 2025, la sostituisce.

## Risultato sui dati reali (download del 2 dicembre 2026)

- Fine dello sviluppo: **18 dicembre 2024**. Gap scartato: 19, 20, 23, 27 e 30 dicembre 2024.
  L'holdout parte dal 2 gennaio 2025.
- Sviluppo: 198 titoli (OROX.MI non ha dati prima del 2025), 689.064 righe, di cui 684.104 valide.
- Sospensioni: 12 periodi su 9 titoli, 4.908 giorni resi mancanti (i più lunghi: EPH.MI
  2015-2024, OLI.MI 2016-2023, WIIT.MI 2017-2018, BMPS.MI 2016-2017).
- Picchi: 24 errori di quotazione su 17 titoli, 64 giorni resi mancanti (per esempio UD.MI 10 volte
  il prezzo per un giorno a dicembre 2023, MFEA.MI e MFEB.MI un quinto del prezzo il 23/10/2023).
- Raggruppamenti non rettificati: 4 titoli, 9.550 righe tolte (OPS.MI 1:250 nel 2024, EUK.MI ×15
  nel 2012, AEDES.MI e TSL.MI).
- Altri salti oltre il 40% tenuti: 38 su 20 titoli, nel grafico `jumps_to_review.png` i 30 più
  grandi.
- Dividendi futuri: il fattore di riscalatura va da 1,00 a 1,45 (mediana 1,04). Senza la
  correzione, i prezzi del 2024 avrebbero "saputo" dei dividendi pagati fino a fine 2026.
- Titoli acquistabili nell'ultimo giorno di sviluppo: 125.

## Casi da guardare nel grafico

- **AUTME.MI, aprile 2024**: il prezzo passa da 7,6 a 14,8 €, resta fermo per 11 giorni, poi
  scende a 4,2 e 2,2 €, molto sotto il livello di partenza. Non è un picco che rientra, quindi la
  regola dei picchi non lo prende. Potrebbe essere una distribuzione straordinaria non rettificata
  da Yahoo (non verificato).
- **EPH.MI, 2024**: dopo la sospensione il prezzo scende da circa 10.000 a 2 € in pochi mesi, poi
  resta piatto. Possibili raggruppamenti non rettificati sotto la soglia di 4 volte.

Gli altri sembrano movimenti veri (crolli, rimbalzi, aumenti di capitale).

Decisione dell'utente (2 dicembre 2026): AUTME.MI ed EPH.MI restano nei dati.

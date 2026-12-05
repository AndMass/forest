# Incremento 29: ingresso a più canali di LSTM e GRU

Le decisioni sono in [decisioni.md](decisioni.md). LSTM e GRU possono leggere, per ogni giorno
della finestra, le feature di `src/forest/features.py` accanto al rendimento, e possono scalare
ogni finestra per la volatilità del titolo come DeepAR. Tutto è spento di default: la rete di
oggi non cambia e i risultati già in cache restano validi. Il codice è testato su dati finti; le
ablazioni si lanciano sul Mac.

## Cosa c'è

- `models.lstm.features` e `models.gru.features`: l'elenco delle feature in ingresso, vuoto di
  default. Ogni feature è un canale in più per ognuno dei 60 giorni, standardizzato con le
  statistiche del solo training. Un campione serve solo se tutti i canali sono noti per tutta la
  finestra.
- `input_scale`: `global` (default) è la scala di oggi, una sola per tutti i titoli. `window`
  divide i rendimenti di ogni finestra e il suo obiettivo per la deviazione standard di quei
  rendimenti, aggiunge il log della deviazione come ultimo canale e riporta la previsione alla
  scala del titolo. Una finestra senza movimenti (deviazione zero) non ha scala ed è esclusa.
- `distance_high` è uscita dal catalogo: era un doppione del momentum.
- `run_model.py`, `compare_variant.py` e `tune_model.py` leggono anche il FTSE MIB, che serve
  a `index_return`.

I test controllano tra l'altro che una rete con la feature `intraday` impari un segnale che i
soli rendimenti non vedono, che con le feature nessuna previsione usi dati successivi, e che con
`window` la previsione torni alla scala giusta.

## Sul Mac: le sei ablazioni dell'LSTM

```bash
cd ~/projects/forest
git fetch origin && git checkout claude/project-thread-wgi55x && git pull --ff-only
uv sync
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set "features=[volatility,momentum]"
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set "features=[range,gap,intraday]"
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set "features=[volume_ratio,turnover]"
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set input_scale=window
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set "features=[index_return]"
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set "features=[relative_return]"
```

Le virgolette servono: senza, zsh legge le parentesi quadre come un modello di nomi di file.
Ogni comando addestra solo la variante (3 semi per 3 anni di validazione, orizzonte 5 giorni):
la configurazione attuale è già in `artifacts/variants/lstm/lstm_results.csv` dalle varianti di
architettura. Le reti con più canali hanno finestre più grandi in memoria e sono un po' più
lente di quella di oggi. Un comando interrotto riprende da dove era arrivato.

Ogni comando stampa la tabella del confronto e la salva in
`artifacts/variants/lstm/lstm_summary_<variante>.csv`.

## Come si legge

- Una variante vince se l'IC medio supera quello attuale (0,062) di più della deviazione tra i
  semi, come per le varianti di architettura.
- Il momentum usa 252 sedute: con la finestra di 60 giorni un titolo dà campioni solo dopo circa
  312 sedute di storia. Sugli anni di validazione non cambia nulla, perché un titolo diventa
  acquistabile dopo 504 sedute.
- I gruppi vincenti si provano poi insieme, e sul GRU; solo la combinazione scelta, con l'ok
  dell'utente, accende le feature in `default.yaml`.

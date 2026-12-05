# Incremento 35: selezione delle feature del TFT

Le decisioni sono in [decisioni.md](decisioni.md). Il TFT può leggere, accanto ai rendimenti, le
feature di `src/forest/features.py` e può scalare ogni finestra per la volatilità del titolo come
DeepAR. Tutto è spento di default: la rete di oggi non cambia e le reti e i risultati già salvati
restano validi. Il codice è testato su dati finti; le ablazioni si lanciano sul Mac.

## Cosa c'è

- `models.tft.features`: l'elenco delle feature, vuoto di default. Ogni feature è una variabile
  in più dell'encoder, nota solo fino al giorno della previsione: la parte del TFT che guarda i 5
  giorni previsti non la vede. La rete di selezione delle variabili del TFT la pesa come i
  rendimenti, e si standardizza con media e deviazione del solo training.
- Un campione serve solo se il rendimento e tutte le feature sono noti per tutti i 60 giorni:
  una feature mancante spezza la serie come una sospensione. Le tabelle sono quelle di
  `pf_data.py`, in comune con DeepAR (incremento 34).
- `models.tft.input_scale`: `global` (default) è la scala di oggi, una sola per tutti i titoli.
  `window` divide i rendimenti e l'obiettivo di ogni finestra per la deviazione standard dei
  suoi rendimenti, dà alla rete il log di quella deviazione e riporta la previsione alla scala
  del titolo, con lo stesso codice di DeepAR.
- `compare_variant.py --model tft` (dall'incremento 33), `run_model.py --model tft` e
  `tune_model.py --model tft` passano le impostazioni delle feature al TFT.

I test controllano tra l'altro che un TFT con la feature `intraday` impari un segnale che i soli
rendimenti non vedono, che i valori delle feature nei giorni previsti non cambino la previsione,
che con le feature nessuna previsione usi dati successivi e che con `window` ogni finestra sia
divisa per la propria deviazione e la previsione torni alla scala giusta.

## Sul Mac: le sei ablazioni

Dopo le ricerche di LSTM e GRU e le ablazioni di NeuralProphet e DeepAR, in un solo comando:

```bash
cd ~/projects/forest
git checkout main && git pull --ff-only
uv sync
for v in "features=[relative_return]" "features=[index_return]" "features=[range,gap,intraday]" \
         "input_scale=window" "features=[volatility,momentum]" "features=[volume_ratio,turnover]"; do
  caffeinate -i uv run python scripts/compare_variant.py --model tft --set "$v" || break
done
```

Le varianti girano nell'ordine deciso: relativo, indice, giorno, scala per titolo, prezzo,
volumi. Ogni variante addestra 9 reti (3 semi per 3 anni di validazione, orizzonte 5 giorni). La
prima addestra anche il TFT attuale, mai misurato su questi anni, che poi resta in
`artifacts/variants/tft/tft_results.csv` per le altre. Con circa 8-10 minuti per rete sono 63
reti e 10-11 ore: una notte. Le reti con più variabili sono un po' più lente. Si può interrompere
in qualunque momento con Ctrl-C: rilanciando il comando, le reti già finite non si riaddestrano e
le varianti già fatte passano in pochi secondi.

Ogni variante stampa la tabella del confronto e la salva in
`artifacts/variants/tft/tft_summary_<variante>.csv`. Per rivederle tutte alla fine:

```bash
cat artifacts/variants/tft/tft_summary_*.csv
```

## Come si legge

- Una variante vince se l'IC medio supera quello del TFT attuale di più della deviazione tra i
  semi, come per gli altri modelli.
- I gruppi vincenti si provano poi insieme; solo la combinazione scelta, con l'ok dell'utente,
  accende le feature in `default.yaml`. Dopo si lancia la ricerca degli iperparametri del TFT.
- Il momentum usa 252 sedute: con la finestra di 60 giorni un titolo dà campioni solo dopo circa
  312 sedute di storia. Sugli anni di validazione non cambia nulla, perché un titolo diventa
  acquistabile dopo 504 sedute.

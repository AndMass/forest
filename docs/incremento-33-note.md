# Incremento 33: selezione delle feature di NeuralProphet

Le decisioni sono in [decisioni.md](decisioni.md). NeuralProphet può leggere, accanto ai
rendimenti, le feature di `src/forest/features.py` come regressori ritardati. Tutto è spento di
default: il modello di oggi non cambia e i risultati già in cache restano validi. Il codice è
testato su dati finti; le ablazioni si lanciano sul Mac.

## Cosa c'è

- `models.neuralprophet.features`: l'elenco delle feature, vuoto di default. Ogni feature entra
  con gli stessi `lookback_days` giorni dei rendimenti e si standardizza con le statistiche del
  solo training. NeuralProphet le passa a una rete loro, con gli strati di `ar_layers`, e somma
  la sua uscita a quella dell'AR-Net: con la rete lineare di oggi è una regressione lineare su
  rendimenti e feature insieme.
- Un giorno conta solo se il rendimento e tutte le feature sono noti, quindi un tratto di un
  titolo si spezza anche dove manca una feature (per esempio un giorno senza apertura per
  `intraday`).
- `compare_variant.py` accetta tutti e cinque i modelli. Il modello si costruisce con
  `make_forecaster` di `src/forest/models/factory.py`, la stessa funzione di `tune_model.py`.
- `run_model.py --model neuralprophet` e `tune_model.py --model neuralprophet` passano le
  impostazioni delle feature al modello.

I test controllano tra l'altro che il modello con la feature `intraday` impari un segnale che i
soli rendimenti non vedono, che con le feature nessuna previsione usi dati successivi e che un
giorno senza una feature spezzi il tratto.

## Sul Mac: le cinque ablazioni

```bash
cd ~/projects/forest
git fetch origin && git checkout claude/project-thread-38vrb1 && git pull --ff-only
uv sync
caffeinate -i uv run python scripts/compare_variant.py --model neuralprophet --set "features=[volatility,momentum]"
caffeinate -i uv run python scripts/compare_variant.py --model neuralprophet --set "features=[range,gap,intraday]"
caffeinate -i uv run python scripts/compare_variant.py --model neuralprophet --set "features=[volume_ratio,turnover]"
caffeinate -i uv run python scripts/compare_variant.py --model neuralprophet --set "features=[index_return]"
caffeinate -i uv run python scripts/compare_variant.py --model neuralprophet --set "features=[relative_return]"
```

Le virgolette servono: senza, zsh legge le parentesi quadre come un modello di nomi di file.
Ogni comando addestra la variante con 3 semi per 3 anni di validazione, orizzonte 5 giorni, sulla
CPU. Il primo comando addestra anche la configurazione attuale, che poi resta in
`artifacts/variants/neuralprophet/neuralprophet_results.csv` per gli altri. Con circa 40 secondi
per rete, ogni comando dovrebbe durare 6-10 minuti, il primo il doppio: le feature allungano la
preparazione dei dati. Un comando interrotto riprende da dove era arrivato.

Ogni comando stampa la tabella del confronto e la salva in
`artifacts/variants/neuralprophet/neuralprophet_summary_<variante>.csv`.

## Come si legge

- Una variante vince se l'IC medio supera quello attuale di più della deviazione tra i semi,
  come per LSTM e GRU.
- Con la rete lineare relativo e indice dicono cose simili: il modello vede già il rendimento
  del titolo, e il rendimento relativo è quel rendimento meno la media dei titoli del giorno.
- I gruppi vincenti si provano poi insieme; solo la combinazione scelta, con l'ok dell'utente,
  accende le feature in `default.yaml`. Dopo si lancia la ricerca degli iperparametri di
  NeuralProphet.

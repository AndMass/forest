# Incremento 34: selezione delle feature di DeepAR

Le decisioni sono in [decisioni.md](decisioni.md). DeepAR può leggere, accanto ai rendimenti, le
feature di `src/forest/features.py`, una per ingresso. È tutto spento di default: la rete di oggi
non cambia, e le reti e i risultati già salvati sul Mac restano validi. Il codice è testato su
dati finti; le ablazioni si lanciano sul Mac.

## Come DeepAR legge le feature

DeepAR prevede un giorno alla volta: per il giorno 1 legge la finestra dei 60 giorni fino a t,
per i giorni dal 2 al 5 riusa la propria previsione del giorno prima. pytorch-forecasting vuole
che ogni ingresso della finestra ci sia anche nei giorni previsti, ma la sera di t le feature di
domani non si conoscono. Per questo:

- le feature entrano in tutti i giorni della finestra, compreso t, come in LSTM e GRU;
- nei 5 giorni previsti la rete le riceve a zero, cioè alla media del training: "nessuna
  informazione". Succede in training e in previsione allo stesso modo, quindi la rete impara
  proprio la situazione in cui verrà usata.

Ogni feature è standardizzata con le righe di training. Un giorno entra nella serie di un titolo
solo se il rendimento e tutte le feature sono noti: una feature mancante spezza la serie come un
prezzo mancante. Il momentum usa 252 sedute, quindi la serie di un titolo comincia circa un anno
dopo; sugli anni di validazione non cambia nulla, perché un titolo diventa acquistabile dopo 504
sedute.

I test controllano tra l'altro che una rete con la feature `intraday` impari un segnale che i
soli rendimenti non vedono (correlazione oltre 0,9 contro meno di 0,2), che le feature dei giorni
previsti non cambino nulla, e che nessuna previsione usi dati successivi.

## Sul Mac: le cinque ablazioni

Servono anche le modifiche a `compare_variant.py` dell'incremento 33 (NeuralProphet), che lo
estende a tutti i modelli.

```bash
cd ~/projects/forest
git checkout main && git pull --ff-only
uv sync
caffeinate -i uv run python scripts/compare_variant.py --model deepar --set "features=[relative_return]"
caffeinate -i uv run python scripts/compare_variant.py --model deepar --set "features=[index_return]"
caffeinate -i uv run python scripts/compare_variant.py --model deepar --set "features=[range,gap,intraday]"
caffeinate -i uv run python scripts/compare_variant.py --model deepar --set "features=[volatility,momentum]"
caffeinate -i uv run python scripts/compare_variant.py --model deepar --set "features=[volume_ratio,turnover]"
```

Le virgolette servono: senza, zsh legge le parentesi quadre come un modello di nomi di file.
Ogni comando addestra la variante con 3 semi per 3 anni di validazione (9 reti, orizzonte 5
giorni). Il primo addestra anche la configurazione attuale, che poi resta in cache per gli
altri. Una rete DeepAR richiede circa 4-5 minuti: circa 80 minuti il primo comando, circa 40
ciascuno degli altri, circa 4-5 ore in tutto. Un comando interrotto riprende da dove era
arrivato.

Ogni comando stampa la tabella del confronto e la salva in
`artifacts/variants/deepar/deepar_summary_<variante>.csv`.

## Come si legge

- Una variante vince se l'IC medio supera quello attuale di più della deviazione tra i semi,
  come per LSTM e GRU.
- I gruppi vincenti si provano poi insieme; solo la combinazione scelta, con l'ok dell'utente,
  accende le feature in `default.yaml`. Dopo si fa la ricerca degli iperparametri di DeepAR.

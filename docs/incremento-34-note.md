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

## Esito

Ablazione sul Mac del 5 dicembre 2026 (IC medio a 5 giorni sui semi 42, 43 e 44; tra parentesi
la deviazione tra i semi):

| Variante | IC | Guadagno | Esito |
|----------|----|----------|-------|
| attuale | 0,0491 (0,0059) | | |
| relativo: `relative_return` | 0,0518 (0,0083) | +0,0027 | pari |
| indice: `index_return` | 0,0577 (0,0067) | +0,0086 | vince |
| giorno: `range`, `gap`, `intraday` | 0,0510 (0,0091) | +0,0019 | pari |
| prezzo: `volatility`, `momentum` | 0,0511 (0,0101) | +0,0020 | pari |
| volumi: `volume_ratio`, `turnover` | 0,0368 (0,0077) | −0,0124 | perde |

Vince solo il rendimento del FTSE MIB, con un guadagno pari a 1,3 volte la deviazione tra i semi:
un margine più sottile di quello del rendimento relativo sull'LSTM (5 volte). È il contrario di
LSTM e GRU, dove vinceva il relativo; i volumi perdono su tutti e tre i modelli. Con un solo
vincente non serve la prova dei vincenti insieme: per scelta dell'utente `features:
[index_return]` è ora la configurazione attuale di DeepAR. Gli anni di validazione sono anche anni
di test di altri fold e il margine è sottile, quindi il guadagno vero può essere più piccolo: il
giudice finale resta l'holdout. Ogni sera DeepAR ha bisogno anche della chiusura del FTSE MIB.

Le reti dell'ablazione hanno richiesto circa 1,5-2 minuti l'una, non 4-5: le 54 reti sono finite
in circa un'ora e mezza.

Conseguenze sul Mac, quando il Mac è libero:

```bash
git checkout main && git pull --ff-only
caffeinate -i uv run python scripts/tune_model.py --model deepar
```

La ricerca degli iperparametri di DeepAR parte con la feature accesa. Se esiste già
`artifacts/tuning/deepar` da una ricerca senza feature, spostala prima, come per l'LSTM.
`run_model.py --model deepar` salva le previsioni in una cache nuova e va rilanciato dopo la
scelta degli iperparametri.

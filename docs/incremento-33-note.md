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
- Prima delle ablazioni pensavamo che con la rete lineare relativo e indice dicessero cose
  simili. Non è così: vedi l'esito.
- I gruppi vincenti si provano poi insieme; solo la combinazione scelta, con l'ok dell'utente,
  accende le feature in `default.yaml`. Dopo si lancia la ricerca degli iperparametri di
  NeuralProphet.

## Esito

Ablazione sul Mac del 5 dicembre 2026 (IC medio a 5 giorni sui semi 42, 43 e 44; tra parentesi
la deviazione tra i semi):

| Variante | IC | Guadagno | Esito |
|----------|----|----------|-------|
| attuale | 0,0180 (0,0107) | | |
| prezzo: `volatility`, `momentum` | 0,0322 (0,0064) | +0,0142 | vince |
| giorno: `range`, `gap`, `intraday` | 0,0564 (0,0028) | +0,0384 | vince |
| volumi: `volume_ratio`, `turnover` | 0,0242 (0,0149) | +0,0062 | pari |
| indice: `index_return` | 0,0251 (0,0135) | +0,0072 | pari |
| relativo: `relative_return` | 0,0528 (0,0026) | +0,0348 | vince |
| i tre vincenti insieme | 0,0560 (0,0010) | +0,0381 | vince |
| giorno e relativo | 0,0699 (0,0001) | +0,0519 | vince |

Senza feature NeuralProphet lineare è molto sotto LSTM e GRU (0,018 contro circa 0,062) e
instabile tra i semi. Con i prezzi del giorno o con il rendimento relativo arriva a 0,053-0,056,
vicino alle reti ricorrenti senza feature. I prezzi del giorno e il gruppo prezzo, che su LSTM
e GRU pareggiavano o perdevano, qui vincono: un'ipotesi, non verificata, è che le reti
ricorrenti ricavino da sole qualcosa di simile dai rendimenti e un modello lineare no. Il
movimento tra apertura e chiusura era anche il segnale più stabile del filtro rapido sul
2007-2013.

Il rendimento relativo vale il doppio di quello del FTSE MIB, al contrario di quanto ci
aspettavamo: la media di tutti i titoli del giorno, piccoli compresi, non è l'indice, che pesa
solo i 40 titoli più grandi in base alla capitalizzazione.

I tre gruppi insieme non superano i prezzi del giorno da soli, mentre giorno e relativo insieme,
senza il gruppo prezzo, arrivano a 0,0699: +0,0135 sul giorno da solo, cinque volte la
deviazione tra i semi, e quanto l'LSTM con il rendimento relativo (0,0710). È il gruppo prezzo a
peggiorare la combinazione; un'ipotesi, non verificata, è che volatilità e momentum, quasi fermi
per 60 giorni, diano al modello lineare 120 ingressi quasi uguali tra loro.

NeuralProphet legge quindi i prezzi del giorno e il rendimento relativo, `features: [range, gap,
intraday, relative_return]`. Il modello ha 301 parametri a 1 giorno e 1.501 a 5 giorni (prima 61
e 301). La coppia è il settimo confronto sugli stessi anni di validazione, che sono anche anni di
test di altri fold: il guadagno vero è probabilmente più piccolo, e il giudice finale resta
l'holdout. Per le previsioni di ogni sera servono anche apertura, massimo e minimo del giorno di
ogni titolo.

Sul Mac, dopo le ricerche di LSTM e GRU:

```bash
git checkout main && git pull --ff-only
caffeinate -i uv run python scripts/tune_model.py --model neuralprophet
```

Se esiste già `artifacts/tuning/neuralprophet` da una ricerca senza feature, spostala prima, come
per l'LSTM. `run_model.py --model neuralprophet` salva le previsioni in una cache nuova e va
lanciato dopo la scelta degli iperparametri.

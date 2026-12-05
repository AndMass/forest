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

## Esito sull'LSTM

Ablazione sul Mac del 5 dicembre 2026 (IC medio a 5 giorni sui semi 42, 43 e 44; tra parentesi
la deviazione tra i semi):

| Variante | IC | Guadagno | Esito |
|----------|----|----------|-------|
| attuale | 0,0619 (0,0017) | | |
| prezzo: `volatility`, `momentum` | 0,0521 (0,0026) | −0,0098 | perde |
| giorno: `range`, `gap`, `intraday` | 0,0602 (0,0009) | −0,0017 | pari |
| volumi: `volume_ratio`, `turnover` | 0,0488 (0,0012) | −0,0131 | perde |
| scala per finestra | 0,0572 (0,0027) | −0,0047 | perde |
| indice: `index_return` | 0,0614 (0,0029) | −0,0005 | pari |
| relativo: `relative_return` | 0,0710 (0,0013) | +0,0091 | vince |

Vince solo il rendimento relativo, con un guadagno pari a cinque volte la deviazione tra i semi:
dopo l'attenzione è il miglioramento più grande. L'IC confronta i titoli tra loro nello stesso
giorno, e il rendimento relativo toglie il movimento comune del mercato lasciando quello proprio
del titolo, sugli stessi campioni della rete attuale. Il rendimento del FTSE MIB da solo non
aggiunge nulla. Momentum e volatilità peggiorano nonostante il filtro rapido: un'ipotesi, non
verificata, è che valori quasi fermi ripetuti per 60 giorni aiutino la rete a imparare a memoria
il training.

Con un solo gruppo vincente la combinazione finale è il solo relativo: `features:
[relative_return]` è ora la configurazione attuale dell'LSTM. Gli anni di validazione sono anche
anni di test di altri fold, quindi il guadagno vero è probabilmente un po' più piccolo: il
giudice finale resta l'holdout.

Conseguenze sul Mac, dopo che le ablazioni del GRU sono finite:

```bash
git checkout main && git pull --ff-only
mv artifacts/tuning/lstm artifacts/tuning/lstm_senza_feature   # la ricerca vecchia non riparte
caffeinate -i uv run python scripts/tune_model.py --model lstm
```

`run_model.py --model lstm` salva le previsioni in una cache nuova e va rilanciato dopo la scelta
degli iperparametri.

## Esito sul GRU

Le stesse sei varianti, sul Mac il 5 dicembre 2026, poi la coppia dei vincenti:

| Variante | IC | Guadagno | Esito |
|----------|----|----------|-------|
| attuale | 0,0631 (0,0025) | | |
| prezzo: `volatility`, `momentum` | 0,0490 (0,0055) | −0,0141 | perde |
| giorno: `range`, `gap`, `intraday` | 0,0662 (0,0039) | +0,0031 | pari |
| volumi: `volume_ratio`, `turnover` | 0,0558 (0,0035) | −0,0073 | perde |
| scala per finestra | 0,0609 (0,0043) | −0,0022 | pari |
| indice: `index_return` | 0,0728 (0,0027) | +0,0097 | vince |
| relativo: `relative_return` | 0,0744 (0,0014) | +0,0113 | vince |
| relativo e indice | 0,0773 (0,0029) | +0,0142 | vince |

Lo schema è quello dell'LSTM: prezzo e volumi perdono, il relativo vince. Sul GRU vince anche il
rendimento del FTSE MIB, che sull'LSTM pareggiava. La coppia supera il solo relativo di 0,0029,
quanto la deviazione tra i semi: un margine al limite. Per scelta dell'utente il GRU legge, come
l'LSTM, il solo rendimento relativo: `features: [relative_return]`. Il margine della coppia è
dentro il rumore, sull'LSTM l'indice pareggiava, e così il modello non dipende ogni sera anche
dalla chiusura del FTSE MIB.

Sul Mac, dopo la ricerca dell'LSTM:

```bash
git checkout main && git pull --ff-only
caffeinate -i uv run python scripts/tune_model.py --model gru
```

Se esiste già `artifacts/tuning/gru` da una ricerca senza feature, spostala prima, come per
l'LSTM.

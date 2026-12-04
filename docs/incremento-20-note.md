# Incremento 20: architettura di LSTM e GRU, A1 attenzione sulla finestra

Le decisioni sono in [decisioni.md](decisioni.md), l'interruttore è `readout` nelle sezioni
`models.lstm` e `models.gru` di [default.yaml](../configs/default.yaml). Il codice è pronto e
testato su dati finti; il confronto si fa sul Mac, come l'addestramento.

## Cosa c'è

- `src/forest/models/recurrent.py`: la rete ha due letture. `last` (quella di sempre) passa
  all'uscita lo stato dell'ultimo giorno. `attention` dà un punteggio allo stato di ogni giorno
  con uno strato lineare, trasforma i punteggi in pesi che sommano a 1 e passa all'uscita
  l'ultimo stato affiancato alla media pesata degli stati.
- `src/forest/variants.py` e `scripts/compare_variant.py`: il confronto di una variante con la
  configurazione attuale.
- `forest.config.result_settings`: le impostazioni che identificano i risultati. Una variante
  spenta non ne fa parte, quindi la cache di `run_model.py` e la ricerca del tuning già avviata
  restano valide.

## Come funziona il confronto

- La configurazione attuale è `models.<modello>` di `default.yaml`; la variante è la stessa con
  le modifiche di `--set`.
- Entrambe si addestrano come una prova del tuning: per ogni anno di validazione di
  `tuning.years` (2014, 2018, 2021) una rete sul fold rolling, con lo stop anticipato, e poi l'IC
  dell'orizzonte a 5 giorni su quell'anno. Gli anni di test e l'holdout non si leggono mai.
- Ogni configurazione si addestra con i semi 42, 43 e 44: 9 reti. L'IC di un seme è la media dei
  tre anni.
- Una variante vince se il suo IC medio supera quello attuale di più della deviazione tra i
  semi (la maggiore delle due).
- Ogni rete finisce in `lstm_results.csv` appena è pronta: un'esecuzione interrotta riparte, e
  la configurazione attuale si addestra una volta sola per tutte le varianti future.

## Sul Mac

```bash
cd ~/projects/forest
git checkout main && git pull
uv sync
caffeinate -i uv run python scripts/compare_variant.py --model lstm --set readout=attention
```

Non lanciarlo insieme al tuning: si dividerebbero la stessa GPU e la stessa memoria. Se il
tuning è in corso, aspetta che finisca oppure interrompilo con Ctrl-C: riparte da dove era.

**Durata.** La prima volta sono 18 reti, 9 per l'attuale e 9 per la variante: circa 6 volte una
prova del tuning (`user_attrs_minutes` di `trials.csv`, se l'hai già lanciato). Le varianti
successive costano la metà, perché l'attuale è già salvata. Il comando stampa ogni epoca e
l'IC di ogni rete.

Il GRU eredita la variante senza codice in più. Il confronto si fa con `--model gru`, se vuoi
spendere il tempo del Mac anche lì.

## Risultati

In `artifacts/variants/<modello>/`:

- `lstm_results.csv`: una riga per configurazione, seme e anno, con l'IC e i minuti;
- `summary_readout-attention.csv`: l'attuale e la variante, con IC medio sui tre semi
  (`ic_media`), deviazione tra i semi (`ic_dev_std`), `guadagno` sull'attuale e `vince`.

Se la variante vince, decidi tu se accenderla in `default.yaml` (`readout: attention`); poi si
rifà il walk-forward completo con `scripts/run_model.py`, che salva le previsioni in una cache
separata, accanto ai risultati attuali.

## Perché affiancata

Su dati finti dove il rendimento di domani è metà di quello di oggi con il segno opposto, la
lettura `last` impara la regola in 20 epoche. La sola media pesata ne richiede circa 80: non sa
quale giorno sia l'ultimo e deve impararlo dal contenuto degli stati, e con lo stop anticipato
(5 epoche senza miglioramenti) questo la penalizzerebbe sui dati veri, dove contano molto gli
ultimi giorni. Affiancata all'ultimo stato impara la regola in 20 epoche come `last`: il
confronto misura così solo ciò che aggiunge guardare tutta la finestra.

## Esito

Confronto sul Mac del 4 dicembre 2026 (IC medio sui semi 42, 43 e 44; tra parentesi la
deviazione tra i semi):

| Cella | Attuale (`last`) | Attenzione | Guadagno |
|-------|------------------|------------|----------|
| LSTM | 0,040 (0,016) | 0,062 (0,002) | +0,022 |
| GRU | 0,046 (0,007) | 0,063 (0,003) | +0,017 |

L'attenzione vince su entrambe le celle ed è più stabile tra i semi; con l'attenzione le due
celle arrivano quasi allo stesso punto. Su decisione dell'utente `readout: attention` è ora la
configurazione attuale di LSTM e GRU. Gli anni di validazione sono anche anni di test di altri
fold, quindi il guadagno vero è probabilmente un po' più piccolo: il giudice finale resta
l'holdout.

Conseguenze: `run_model.py` salva le previsioni in una cache nuova e va rilanciato; una ricerca
del tuning avviata con `readout: last` non riparte (le impostazioni fisse sono cambiate) e va
rifatta con l'attenzione; nei confronti successivi, come A3, il riferimento è la rete con
l'attenzione.

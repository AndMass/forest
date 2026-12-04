# Incremento 7: Temporal Fusion Transformer

Le decisioni sono in [decisioni.md](decisioni.md), i parametri nella sezione `models.tft` di
[default.yaml](../configs/default.yaml). Il codice è pronto e testato; l'addestramento si fa
sul Mac, come deciso.

## Cosa c'è

- `src/forest/models/pf_data.py` (solo numpy e pandas): dai dati di sviluppo alle tabelle
  lunghe che usa pytorch-forecasting. È in comune con DeepAR (incremento 8).
- `src/forest/models/pf_train.py` (torch e Lightning): l'addestramento comune ai modelli di
  pytorch-forecasting. Fa early stopping sulla validazione, tiene i pesi della miglior epoca e
  sceglie il device. Anche questo serve a DeepAR.
- `src/forest/models/tft.py`: il TFT con `fit` e `predict`, come l'LSTM.
- `scripts/benchmark_tft.py`: misura in meno di un minuto la velocità su CPU e MPS.
- `uv run python scripts/run_model.py --model tft`: lo stesso comando dell'LSTM.

## Come funziona

- Un campione è una coppia (titolo, giorno t). In ingresso ci sono i 60 rendimenti logaritmici
  fino a t, come obiettivo i rendimenti dei 5 giorni dopo t. Una sospensione divide il titolo
  in pezzi, e nessuna finestra attraversa un buco.
- Training: i campioni con t nel periodo di training del fold. Validazione: quelli con t
  nell'anno di validazione. Il gap di 5 giorni fa sì che gli obiettivi non sconfinino nel
  periodo successivo.
- Previsione per il giorno t: una serie a parte con solo i 60 rendimenti fino a t e 5 righe
  vuote dopo. La previsione non può vedere dati successivi a t, e un test lo verifica con
  `check_no_lookahead`.
- Orizzonte 1 = mediana del primo giorno; orizzonte 5 = somma delle mediane dei 5 giorni.
  Prezzo previsto = chiusura aggiustata di oggi × exp(rendimento previsto).
- Ogni rete viene salvata in `artifacts/models/tft/<impostazioni>/networks/`. L'orizzonte 5
  riusa la rete addestrata per l'orizzonte 1, e un run interrotto riparte senza riaddestrare.
  Expanding e rolling coincidono nel 2012, quindi le reti sono 25 (l'LSTM ne addestra 50).

## Addestramento sul Mac

```bash
cd ~/projects/forest
git checkout main && git pull
uv sync                                          # Python 3.12 e librerie da uv.lock
uv run python scripts/download_data.py           # solo se data/ non c'è ancora sul Mac
uv run python scripts/prepare_data.py
uv run python scripts/benchmark_tft.py           # meno di un minuto: CPU o MPS? bastano 4 worker?
uv run python scripts/run_model.py --model tft --years 2012 --windows expanding   # prova: una rete
uv run python scripts/run_model.py --model tft   # tutto: 2 finestre x 2 orizzonti x 13 anni = 25 reti
```

Il comando stampa ogni epoca. Se si interrompe, rilanciarlo riprende dalla cache. La prova
del 2012 addestra una sola rete e la usa per entrambi gli orizzonti. Il tempo della prova
moltiplicato per 25 dà un'idea della durata totale, per eccesso, perché gli anni successivi
hanno più dati ma lo stesso numero di batch per epoca.

Ottimizzazioni per il Mac (M2 Pro, 16 GB di memoria unificata):

- **MPS e float32.** Il calcolo va sulla GPU del Mac. Tutti i tensori sono in float32, perché
  MPS non supporta il float64. Le poche operazioni che MPS non ha passano alla CPU
  (`PYTORCH_ENABLE_MPS_FALLBACK=1`) invece di fermare il run.
- **Worker persistenti.** pytorch-forecasting prepara ogni campione in Python, e la preparazione
  dei batch può diventare il collo di bottiglia. Se ne occupano 4 processi (`num_workers`).
  Su macOS ogni processo, all'avvio, importa di nuovo torch, quindi restano vivi per tutto il
  fold invece di ripartire a ogni epoca.
- **Epoche di 200 batch.** Ogni epoca usa 200 batch scelti a caso, circa 100.000 finestre. La
  durata è la stessa con expanding e rolling, e l'early stopping controlla la validazione più
  spesso.
- **Niente lavoro superfluo.** Durante il training si calcola solo la perdita, senza metriche
  extra, senza logger e senza checkpoint su disco: i pesi migliori restano in memoria. Le
  previsioni si fanno a lotti da 4.096, e dopo ogni fold la memoria della GPU viene liberata.
- **Niente float16.** La maschera dell'attenzione del TFT usa -1e9, che in float16 trabocca:
  la mixed precision darebbe NaN.

`benchmark_tft.py` misura sulla tua macchina la preparazione dei batch (con 0 e 4 worker) e
l'addestramento su CPU e MPS. Si sceglie il device con `models.tft.device` in configurazione
oppure con `--device cpu|mps` da riga di comando. Se la preparazione dei batch è più lenta
dell'addestramento, conviene alzare `num_workers` (l'M2 Pro ha 10 o 12 core).

Nel cloud, su 4 CPU e con dati finti, la preparazione arriva a circa 9.000 campioni al secondo
con 4 worker e l'addestramento su CPU a circa 2.900. Un'epoca di training durerebbe quindi
circa 35 secondi, più la validazione. Sono misure di velocità su pochi batch, non un
addestramento del modello.

## Da verificare sul Mac

- MPS non si può provare nel cloud. Se il training su MPS si ferma con un errore, si rilancia
  con `--device cpu` e si segnala l'errore.
- I risultati finiscono in `artifacts/backtests/tft/`, con gli stessi file dell'LSTM.
  `tft_training_log.csv` segna con `reused_network` le reti riusate per l'orizzonte 5.

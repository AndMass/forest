# Incremento 8: DeepAR

Le decisioni sono in [decisioni.md](decisioni.md), i parametri nella sezione `models.deepar` di
[default.yaml](../configs/default.yaml). Il codice è pronto e testato; l'addestramento si fa
sul Mac, come deciso. Nel cloud non è stato addestrato nessun modello: solo test e una misura
di velocità di pochi secondi su dati finti.

## Cosa c'è

- `src/forest/models/deepar.py`: DeepAR con `fit` e `predict`, come gli altri modelli.
- `src/forest/models/pf_data.py` e `pf_train.py`: i dati e l'addestramento in comune con il TFT
  (incremento 7). `pf_data.py` è stato scritto in questo incremento ed è già in main con il TFT.
- `scripts/benchmark_deepar.py`: misura in meno di un minuto la velocità su CPU e MPS.
- `uv run python scripts/run_model.py --model deepar`: lo stesso comando degli altri modelli.

## Come funziona

- Un campione è una coppia (titolo, giorno t): in ingresso i 60 rendimenti logaritmici fino
  a t, come obiettivo i rendimenti dei 5 giorni dopo. Una sospensione divide il titolo in pezzi
  e nessuna finestra attraversa un buco. Training e validazione usano le finestre il cui ultimo
  giorno cade nei rispettivi periodi del fold; il gap di 5 giorni tiene gli obiettivi dentro il
  periodo.
- DeepAR prevede un giorno alla volta: dai rendimenti passati stima media e volatilità del
  rendimento di domani (distribuzione normale). Per il giorno dopo usa la propria previsione
  come se fosse il dato vero. In training, invece, riceve sempre i rendimenti veri.
- **Scala per finestra.** Ogni finestra è divisa per la deviazione standard dei propri 60
  rendimenti, senza togliere la media, e la rete riceve anche il logaritmo di quella
  volatilità. Così un titolo calmo e uno agitato arrivano alla rete sulla stessa scala, e la
  rete sa comunque quale dei due sta guardando. Nessuna statistica viene da fuori della
  finestra, quindi vale anche per i titoli quotati dopo il training.
- **Percorso medio.** La previsione puntuale non è la media di percorsi casuali: a ogni passo
  la media prevista diventa l'ingresso del passo dopo. A 1 giorno è esattamente la media della
  distribuzione (un test lo verifica). Con i campioni casuali il rumore supera le differenze
  tra titoli: su dati finti, anche con 4.000 percorsi la media dei campioni si scostava dalla
  media esatta fino a 0,07%, quanto la previsione stessa.
- Orizzonte 1 = media del primo giorno; orizzonte 5 = somma delle medie dei 5 giorni. Prezzo
  previsto = chiusura aggiustata di oggi × exp(rendimento previsto).
- Previsione per il giorno t: una serie a parte con solo i 60 rendimenti fino a t e 5 righe
  vuote dopo. La previsione non può vedere dati successivi a t, e un test lo verifica con
  `check_no_lookahead`.
- Ogni rete viene salvata in `artifacts/models/deepar/<impostazioni>/networks/`. L'orizzonte 5
  riusa la rete addestrata per l'orizzonte 1, e un run interrotto riparte senza riaddestrare.
  Expanding e rolling coincidono nel 2012, quindi le reti sono 25.

## Addestramento sul Mac

```bash
cd ~/projects/forest
git checkout main && git pull
uv sync                                          # Python 3.12 e librerie da uv.lock
uv run python scripts/download_data.py           # solo se data/ non c'è ancora sul Mac
uv run python scripts/prepare_data.py
uv run python scripts/benchmark_deepar.py        # meno di un minuto: CPU o MPS? bastano 4 worker?
uv run python scripts/run_model.py --model deepar --years 2012 --windows expanding   # prova: una rete
uv run python scripts/run_model.py --model deepar   # tutto: 2 finestre x 2 orizzonti x 13 anni = 25 reti
```

Il comando stampa ogni epoca con il tempo trascorso, e `deepar_training_log.csv` riporta il numero
di finestre di training di ogni fold. Se si interrompe, rilanciarlo riprende dalla cache.

**Durata.** Ogni epoca passa tutto il training, come l'LSTM, quindi le epoche si allungano
con gli anni: il 2024 expanding ha almeno quattro volte le finestre del 2012. Per avere epoche
di durata fissa, come nel TFT, basta mettere un numero in `models.deepar.batches_per_epoch`
(per esempio 200, cioè circa 200.000 finestre per epoca).

## Ottimizzazioni per il Mac (M2 Pro, 16 GB)

Quelle comuni con il TFT sono in `pf_train.py`: MPS con ripiego sulla CPU per le operazioni
mancanti, float32, 4 processi persistenti che preparano i batch, pesi migliori tenuti in
memoria senza checkpoint, memoria della GPU liberata dopo ogni fold. In più, per DeepAR:

- **Niente compattazione delle sequenze.** La libreria compatta le sequenze di lunghezza
  diversa a ogni batch, e per farlo copia le lunghezze sulla CPU: su MPS è un'attesa a ogni
  passo. Qui tutte le finestre sono lunghe 60, quindi la rete salta la compattazione. Un test
  verifica che il risultato sia identico.
- **Niente campionamenti per il log.** Durante il training la libreria estrae 20 percorsi per
  ogni finestra solo per scrivere metriche che qui non si usano. Ora si calcola solo la
  perdita.
- **Previsione senza campioni.** Il percorso medio fa 5 passi della rete invece di 5 passi su
  100 percorsi.

`benchmark_deepar.py` misura sul tuo Mac la preparazione dei batch (con 0 e 4 worker) e
l'addestramento su CPU e MPS, anche con il DeepAR originale della libreria per confronto. Si
sceglie il device con `models.deepar.device` oppure con `--device cpu|mps`. Se la preparazione
dei batch è più lenta dell'addestramento conviene alzare `num_workers`: l'M2 Pro ha 10 o 12
core.

Nel cloud, su 4 CPU e con dati finti, la preparazione arriva a circa 7.500 finestre al secondo
con 4 worker e l'addestramento su CPU a circa 4.000: circa 25 secondi ogni 100.000 finestre di
training, più la validazione. Sulla CPU saltare la compattazione non cambia la velocità; il
guadagno atteso è su MPS e va misurato sul Mac.

## Da verificare sul Mac

- MPS non si può provare nel cloud. Se il training su MPS si ferma con un errore, si rilancia
  con `--device cpu` e si segnala l'errore.
- I risultati finiscono in `artifacts/backtests/deepar/`, con gli stessi file degli altri
  modelli. `deepar_training_log.csv` segna con `reused_network` le reti riusate per l'orizzonte 5.

# Incremento 19: ricerca degli iperparametri

Le decisioni sono in [decisioni.md](decisioni.md), i parametri nella sezione `tuning` di
[default.yaml](../configs/default.yaml). Il codice è pronto e testato su dati finti; la ricerca
si fa sul Mac, come l'addestramento. Copre tutti e cinque i modelli: LSTM, GRU, NeuralProphet,
DeepAR e TFT.

## Come sono stati scelti i valori attuali

Nessun valore è stato cercato sui dati. Sono stati proposti nell'intervista di ogni modello,
come valori standard per reti piccole o presi dagli esempi delle librerie, e confermati
dall'utente. Già l'intervista dell'LSTM rimandava la ricerca automatica a un incremento a parte.

## Cosa c'è

- `src/forest/tuning.py`: sceglie i fold, misura l'information coefficient sugli anni di
  validazione e guida Optuna (prova 0, ripresa, ripetizioni con altri semi, tabella finale).
- `scripts/tune_model.py`: il comando da lanciare sul Mac.
- Optuna nel gruppo `models` delle dipendenze.

## Come funziona

- **Una prova** è una combinazione di valori dallo spazio di ricerca. Per ogni anno di
  validazione (2014, 2018 e 2021) si addestra una rete come nel walk-forward rolling, con lo
  stop anticipato sulla validazione, e poi la rete ordina i titoli acquistabili in ogni giorno
  di quell'anno. Il punteggio della prova è l'information coefficient medio dei tre anni.
- **Niente test e niente holdout.** Una prova legge i dati fino al giorno prima dell'anno di
  test del fold, mai oltre (un test lo verifica). Gli anni di validazione però sono anche anni
  di test di altri fold: scegliere guardandoli rende un po' ottimista il backtest 2012-2024.
  Il giudice finale resta l'holdout.
- **Prova 0.** La prima prova è la configurazione attuale: dà il termine di paragone e il tempo
  di una prova sul Mac.
- **Optuna.** Le prime 10 prove sono casuali, le successive si concentrano vicino alle migliori
  (campionatore TPE, seme 42).
- **Ripetizioni.** Dopo 20 prove completate, le 3 migliori e la configurazione attuale si
  ripetono con i semi 43 e 44. Con dati così rumorosi una differenza piccola tra due prove può
  essere solo fortuna del seme.
- Con un solo strato il dropout non ha effetto, perché agisce tra gli strati.

## Sul Mac

```bash
cd ~/projects/forest
git checkout main && git pull
uv sync                                          # Python 3.12 e librerie da uv.lock, Optuna compreso
uv run python scripts/download_data.py           # solo se data/ non c'è ancora sul Mac
uv run python scripts/prepare_data.py            # solo se manca data/processed/dev.parquet
uv run python scripts/benchmark_device.py        # pochi secondi: cpu o mps? Il valore va in models.lstm.device
caffeinate -i uv run python scripts/tune_model.py --model lstm
```

Il device va scelto prima di partire: una ricerca riparte solo con lo stesso device, gli stessi
dati e gli stessi parametri fissi, altrimenti lo script si ferma e chiede di spostare la cartella.

**Durata.** Il comando stampa ogni epoca e, alla fine di ogni anno, il suo IC. Il tempo della
prova 0 è anche nella colonna `user_attrs_minutes` di `lstm_trials.csv`. In tutto sono 20 prove
più 6-8 ripetizioni: moltiplica il tempo della prova 0 per circa 27. È una stima grossolana, perché
120 giorni di storia, 3 strati o 128 unità costano più della configurazione attuale. Se la
durata è troppa, interrompi con Ctrl-C e ne parliamo.

**Interruzioni.** Rilanciare lo stesso comando riprende da dove si era fermato: si perde solo
la prova in corso. Una ricerca ripresa usa il seme 42 più il numero di prove già fatte, così non
ripete i valori casuali delle prime prove; per questo non è identica a una ricerca mai interrotta.
Una prova fallita resta in `<modello>_trials.csv` con lo stato `FAIL` e non entra nella classifica.

**Memoria.** Validazione e previsioni passano alla rete blocchi grandi quanto quelli
dell'addestramento (`batch_size`): con blocchi più grandi la prova con 120 giorni, 128 unità e
3 strati aveva esaurito la memoria MPS del Mac.

**GRU.** Dopo l'LSTM, lo stesso comando con `--model gru`, in una cartella separata.

**NeuralProphet.** Dopo il GRU, lo stesso comando con `--model neuralprophet`. Gira sulla CPU
(`models.neuralprophet.device: cpu`), circa 2 ore in tutto. Trend e stagionalità restano spenti:
in un modello globale sommano lo stesso valore a ogni titolo nello stesso giorno, quindi non
cambiano la classifica. Optuna salva gli strati nascosti come testo, per esempio `[32, 32]` in
`neuralprophet_summary.csv`; in `default.yaml` il valore scelto si scrive come lista,
`ar_layers: [32, 32]`.

**DeepAR.** Dopo NeuralProphet, lo stesso comando con `--model deepar`. È la ricerca più lunga
finora: una o due notti, perché ogni epoca legge tutto il training e storia di 120 giorni,
128 unità o 3 strati costano più della configurazione attuale. Interrompere e rilanciare è
normale. Oltre ai valori dell'LSTM prova la cella (`cell`: lstm o gru) e la distribuzione
(`distribution`: normal o student_t). La t di Student non c'è in pytorch-forecasting ed è
scritta in `src/forest/models/deepar.py`: la rete prevede anche i gradi di libertà, sempre
sopra 2. Le reti della ricerca non si salvano in `artifacts/backtests`.

**TFT.** Per ultimo, lo stesso comando con `--model tft`: anche questa una o due notti. Ogni
epoca dura 200 batch, ma 120 giorni di storia, dimensione 64 o 2 strati LSTM pesano di più. Oltre
a storia, dimensione, teste di attenzione, dropout e learning rate prova gli strati dell'LSTM di
encoder e decoder (`lstm_layers`: 1, il valore della libreria, o 2). Con 1 strato le reti TFT già
salvate sul Mac restano valide.

## Risultati

In `artifacts/tuning/<modello>/`, ogni file comincia con il nome del modello:

- `lstm_trials.csv`: ogni prova, con i valori provati, l'IC di ogni anno e la durata;
- `lstm_seeds.csv`: le ripetizioni con gli altri semi;
- `lstm_summary.csv`: le 3 migliori e la configurazione attuale (`attuale`), con l'IC medio sui
  tre semi (`ic_media`) e la sua deviazione standard, dalla migliore.

Se la migliore supera l'attuale di meno della deviazione tra i semi, la differenza è
probabilmente caso. I valori scelti vanno a mano in `models.<modello>` di `default.yaml`, poi si
rifà il walk-forward completo con `scripts/run_model.py`, accanto ai risultati attuali.

## Esiti

IC medio sui semi 42, 43 e 44 negli anni 2014, 2018 e 2021, orizzonte 5 giorni.

| Modello | Attuale | Migliore del tuning | Scelta |
|---------|---------|---------------------|--------|
| LSTM | 0,0710 (60 giorni, 2 strati) | 0,0764 (120 giorni, 1 strato da 64, lr 0,003) | adottata |
| GRU | 0,0744 (60 giorni, 2 strati) | 0,0758 (stessi valori dell'LSTM) | resta l'attuale: sotto il rumore |
| NeuralProphet | 0,0699 (60 giorni, lineare, lr 0,001) | 0,0697 (lr 0,0003, peso 2) | resta l'attuale: è la migliore |
| DeepAR | 0,0577 (60 giorni, 2 strati LSTM, normale) | 0,0833 (120 giorni, 3 strati GRU da 64, dropout 0,4, lr 0,0003, t di Student) | adottata |
| TFT | 0,0608 (60 giorni, hidden 32, 1 strato LSTM) | 0,0630 (120 giorni, 2 strati LSTM) | resta l'attuale: sotto il rumore |

- In LSTM e GRU le prove migliori usano 120 giorni di storia, le peggiori 20. Sull'LSTM 150 giorni
  (0,0698) e 180 (0,0721, deviazione 0,0057) non migliorano rispetto a 120 (0,0757 rifatto con
  `compare_variant.py`).
- Con 1 strato il dropout non entra nella rete: prove con dropout diverso e gli altri valori
  uguali sono la stessa rete. Sul GRU danno numeri identici; sull'LSTM 0,0764 e 0,0752, una
  differenza dovuta solo al calcolo su MPS. Scarti di questo ordine non bastano per scegliere.
- NeuralProphet: gli strati nascosti (`ar_layers` da 32 o 64) peggiorano sempre, con IC fra
  0,025 e 0,037 contro circa 0,07 della rete lineare. Nel tuning le prove con lr 0,0003 avevano
  fatto 0,0715-0,0718 col seme 42, ma con i semi 43 e 44 scendono sotto l'attuale. Su CPU
  NeuralProphet è deterministico: prove con gli stessi parametri danno lo stesso numero.
- DeepAR: la t di Student è la scelta che conta di più, tutte le 9 prove migliori la usano; con
  la normale la migliore arriva a 0,065. Anno per anno la prova 4 fa 0,091, 0,092 e 0,067 nel
  2014, 2018 e 2021, contro 0,094, 0,062 e 0,018 dell'attuale. La prova 17 (1 strato LSTM, t di
  Student) fa 0,0763: lo scarto dalla 4 è sotto la sua deviazione tra i semi (0,0082), ma la 4
  vince nel 2018 e nel 2021 ed è più stabile. La prova 4 prende circa 21 minuti contro 6,5
  dell'attuale.
- DeepAR, finestre più lunghe della prova 4 con `compare_variant.py`: 150 giorni 0,0792
  (deviazione 0,0009) e 180 giorni 0,0876 (0,0049) contro 0,0833 a 120, che rifà esattamente il
  numero del tuning. Né l'uno né l'altro supera la deviazione tra i semi, e 150 fa peggio di 120:
  si resta a 120 giorni.
- TFT: è il modello più variabile tra i semi; l'attuale va da 0,077 (seme 42, la migliore delle
  20 prove) a 0,047 (seme 43), e con tre semi non si distinguono differenze sotto circa 0,01.
  Peggiorano 20 giorni di storia, lr 0,003 e dropout 0,3. La prova 12 è un doppione della 8:
  oltre all'attuale la ripetizione con i semi ha controllato una sola configurazione.

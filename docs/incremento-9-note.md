# Incremento 9: NeuralProphet

Le decisioni sono in [decisioni.md](decisioni.md), i parametri nella sezione
`models.neuralprophet` di [default.yaml](../configs/default.yaml). Il codice è pronto e testato
su dati finti; l'addestramento sui dati veri si fa sul Mac.

## Cosa c'è

- `src/forest/models/segments.py` (solo numpy e pandas): le tabelle lunghe che NeuralProphet
  legge (`ds`, `y`, `ID`), con le sedute numerate in fila e i titoli spezzati nei tratti senza
  buchi.
- `src/forest/models/neural_prophet.py`: il forecaster con `fit`/`predict`, come l'LSTM.
- `scripts/run_model.py --model neuralprophet`: lo stesso comando dell'LSTM, con la stessa
  cache per anno e gli stessi risultati in `artifacts/backtests/neuralprophet/`.

## Come usiamo NeuralProphet

- **Solo la parte autoregressiva (AR-Net).** Trend e stagionalità sono spenti: il calendario è
  fatto di sedute (la seduta n è il giorno n dopo il 1° gennaio 2000), quindi le date non
  significano nulla per il modello, e il passo k della previsione è esattamente la k-esima
  seduta successiva.
- **Un modello globale.** Tutti i titoli insieme, con un'unica media e un'unica deviazione
  calcolate sul training: anche un titolo quotato dopo il training riceve previsioni.
- **Lineare.** Con `ar_layers: []` il modello è una regressione lineare sugli ultimi 60
  rendimenti, con un peso per ritardo e per passo. Per aggiungere strati nascosti basta
  scrivere per esempio `ar_layers: [32, 32]`.
- **Orizzonte di 5 giorni.** Il modello prevede i 5 rendimenti giornalieri successivi; la loro
  somma è il rendimento fino alla chiusura tra 5 sedute.

## Addestramento sul Mac

```bash
cd ~/projects/forest
git pull
uv sync                                          # Python 3.11 e librerie da uv.lock
uv run pytest tests/test_models_neural_prophet.py    # circa 10 secondi: NeuralProphet funziona sul Mac
uv run python scripts/run_model.py --model neuralprophet --years 2012 --windows expanding --horizons 1
uv run python scripts/run_model.py --model neuralprophet   # tutto: 2 finestre x 2 orizzonti x 13 anni
```

La prima esecuzione addestra un solo anno, in un paio di minuti, e serve a vedere i tempi. Il
comando stampa l'andamento di ogni epoca. Se si interrompe, rilanciarlo riprende dalla cache in
`artifacts/models/neuralprophet/`. Expanding e rolling coincidono nel 2012, quindi i modelli
sono 50.

**Tempi stimati.** Prova nel cloud su dati finti di 200 titoli dal 2007 al 2024, con 4 CPU: nel
fold più grande (expanding 2024, circa 600.000 campioni) servono circa 11 secondi per preparare
i dati, 5 secondi per epoca e 5 secondi per le previsioni dell'anno, con 2,6 GB di memoria. I
fold rolling hanno meno di un terzo dei campioni. In tutto si va da circa un'ora a due ore e
mezza, a seconda di quante epoche servono prima dello stop.

**CPU o MPS.** La configurazione usa la CPU. Il modello ha poche centinaia di pesi: quasi tutto
il tempo va nella preparazione dei campioni e dei batch, che NeuralProphet fa in Python, e nel
cloud 1 o 4 thread danno la stessa velocità. NeuralProphet 0.9 inoltre non è verificato su MPS.
Per provare comunque la GPU:

```bash
uv run python scripts/run_model.py --model neuralprophet --years 2012 --windows expanding --horizons 1 --device mps
```

e confrontare i minuti con la prova su CPU. La cache è separata per device.

## Ottimizzazioni

- Learning rate fisso: NeuralProphet di default lo cerca da solo a ogni addestramento, con
  qualche centinaio di batch in più e un valore che cambia da un anno all'altro.
- Le previsioni usano un trainer di Lightning senza logger: prima ogni chiamata riscriveva gli
  iperparametri su TensorBoard. Per un anno di 200 titoli si passa da 11 a 5 secondi.
- Log e checkpoint di Lightning vanno in una cartella temporanea, cancellata alla fine: niente
  `lightning_logs/` nel repository.
- Dopo l'addestramento i campioni di training vengono liberati prima delle previsioni.

## Problemi di NeuralProphet 0.9 aggirati

NeuralProphet non è più mantenuto, quindi questi problemi non verranno corretti a monte.

1. L'opzione `drop_missing` toglie i campioni con buchi dalle tabelle ma non da quelli usati per
   l'addestramento, e la perdita diventa NaN. I titoli con buchi diventano più serie separate.
2. Il ripristino dell'epoca migliore non scatta mai (confronta il punteggio migliore con sé
   stesso). Il codice ricarica a mano il checkpoint migliore; un test lo verifica.
3. Con callback propri (lo stop anticipato a 5 epoche e il log delle epoche) cerca una classe di
   Lightning rinominata nella 2.0 e tolta nella 2.1: il codice rimette l'alias.
4. Le previsioni per data di partenza (`raw=True`) perdono il nome della serie e l'estensione
   automatica scarta la previsione dell'ultima seduta. Il codice chiama NeuralProphet per ogni
   tratto e aggiunge da sé le sedute future.
5. Per NeuralProphet "huber" è una SmoothL1 con beta 0,3: il codice usa la Huber di PyTorch con
   delta 1, come l'LSTM.

## Differenze dall'LSTM

- Rete lineare invece di ricorrente.
- Un campione a h giorni richiede che tutti gli h rendimenti giornalieri siano noti, mentre
  all'LSTM basta il prezzo tra h giorni. Cambia solo nei rari casi di un giorno mancante in
  mezzo, per esempio un picco tolto dalla pulizia.
- La standardizzazione usa la stessa media e la stessa deviazione per ingressi e obiettivo
  (sono la stessa serie di rendimenti).

## Risultati

Da compilare dopo l'addestramento sul Mac.

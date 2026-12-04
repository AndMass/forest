# Incremento 27: libreria delle feature e filtro rapido

Le decisioni sono in [decisioni.md](decisioni.md), le impostazioni nella sezione `features` di
[default.yaml](../configs/default.yaml). È il primo passo della selezione delle feature: nessuna
rete cambia, nessun modello legge ancora le feature nuove. Il codice è testato su dati finti; il
filtro si lancia sul Mac e dura pochi secondi.

## Cosa c'è

- `src/forest/features.py`: le dieci feature del catalogo, divise nei gruppi dell'ablazione
  (prezzo, relativo, indice, volumi, giorno), e il filtro rapido. La scala per titolo non è qui:
  non è un canale in più ma un modo di scalare i rendimenti, e arriva con l'ingresso delle reti.
- `scripts/screen_features.py`: il comando del filtro.
- `forest.backtest.panel`: le tabelle dei dati hanno anche massimo, minimo, volumi e, se lo si
  passa a `build_panel`, il FTSE MIB. Le leggono solo le feature.

## Le feature

| Nome | Gruppo | Cosa misura |
|------|--------|-------------|
| `volatility` | prezzo | log della deviazione dei rendimenti degli ultimi 20 giorni |
| `momentum` | prezzo | rendimento logaritmico degli ultimi 12 mesi (252 sedute) |
| `distance_high` | prezzo | distanza logaritmica dal massimo delle ultime 52 settimane, zero o negativa |
| `relative_return` | relativo | rendimento del giorno meno la media dei titoli dello stesso giorno |
| `index_return` | indice | rendimento giornaliero del FTSE MIB, uguale per tutti i titoli |
| `volume_ratio` | volumi | volume del giorno rispetto alla mediana dei 20 giorni prima |
| `turnover` | volumi | controvalore mediano degli ultimi 20 giorni: dimensione e liquidità |
| `range` | giorno | escursione tra massimo e minimo del giorno |
| `gap` | giorno | salto tra la chiusura di ieri e l'apertura di oggi, al netto dei dividendi |
| `intraday` | giorno | rendimento tra apertura e chiusura di oggi |

Ogni valore del giorno t usa solo dati fino alla chiusura di t: un test lo controlla per ogni
feature, calcolandola con e senza i giorni successivi.

## Il filtro rapido

Per ogni feature, giorno per giorno, la correlazione di rango tra la feature e il rendimento dei
5 giorni successivi sui titoli acquistabili: è l'information coefficient (IC) che il tuning usa
per le previsioni, e un test controlla che i due calcoli diano lo stesso numero. Poi la
correlazione di rango media tra ogni coppia di feature.

- **Anni.** Solo il 2007-2013, prima del 2014, il primo anno di validazione su cui si giudicano
  le reti. In pratica i numeri partono da fine 2008, perché un titolo diventa acquistabile dopo
  due anni di storia. Nessun rendimento va oltre il 31 dicembre 2013.
- **Stesso campione.** Tutte le feature si misurano sugli stessi titoli e giorni, quelli in cui
  tutte sono note, così i numeri si confrontano.
- **Escluse.** `index_return` è uguale per tutti i titoli del giorno e non li ordina;
  `relative_return` li ordina esattamente come il rendimento del giorno, che le reti leggono
  già. Le giudica solo l'ablazione.

## Sul Mac

```bash
cd ~/projects/forest
git fetch origin && git checkout claude/project-thread-wgi55x   # oppure main, dopo l'unione
uv sync
uv run python scripts/screen_features.py
```

Serve `data/processed/dev.parquet`, già usato da `compare_variant.py`. Il comando stampa le due
tabelle e le salva in `artifacts/features/`:

- `screen_ic.csv`: per ogni feature l'IC medio, l'IC di ogni anno, quanti anni hanno lo stesso
  segno della media e quanti giorni sono stati usati;
- `screen_correlations.csv`: la correlazione di rango media tra feature.

## Come si legge

- Per una sola feature un IC di 0,02-0,05 è già interessante (per confronto, la LSTM con
  l'attenzione arriva a 0,062 sugli anni di validazione); conta che il segno resti lo stesso
  negli anni. Un IC negativo costante serve quanto uno positivo: la rete impara il verso.
- Un IC vicino a zero non scarta una feature: la volatilità, per esempio, può non ordinare i
  titoli da sola e aiutare la rete come contesto.
- Due feature molto correlate tra loro dicono quasi la stessa cosa: nel prossimo incremento se ne
  può tenere una sola.

I risultati servono a preparare il prossimo incremento, l'ingresso a più canali di LSTM e GRU con le
ablazioni per gruppo.

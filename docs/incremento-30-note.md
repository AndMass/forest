# Incremento 30: capitale ripartito tra i titoli previsti in rialzo

La top 10 a pesi uguali lascia il posto a una strategia che ogni sera guarda tutti i titoli e
ripartisce il capitale tra quelli previsti in rialzo, mai su un titolo solo, cambiando il
portafoglio solo quando conviene. Le scelte sono nel [registro delle decisioni](decisioni.md)
(sezione "Allocazione tra i titoli previsti in rialzo"). Non si addestra nulla: lo script legge
le previsioni che `run_model.py` ha già salvato in `artifacts/models/`.

## Come funziona, ogni giorno

1. I dividendi dei titoli in portafoglio entrano in liquidità, al netto del 26%.
2. All'apertura partono gli ordini decisi la sera prima: prima le vendite, poi gli acquisti, in
   azioni intere. Ogni esecuzione conta per la commissione del giorno.
3. Alla chiusura si valuta il portafoglio.
4. La sera la previsione a 1 giorno di ogni titolo acquistabile entra nell'ottimizzatore di
   Markowitz, che trova i pesi con il miglior rendimento previsto al netto del rischio: tutto
   investito, al massimo il 50% su un titolo. Il rischio è la covarianza dei rendimenti
   dell'ultimo anno.
5. Si confrontano i pesi ottimi con quelli attuali. Il guadagno previsto del cambio, in euro e al
   netto del rischio, deve superare il costo di tutti gli ordini (commissioni del profilo e Tobin
   tax). Se non lo supera non si tocca nulla; se lo supera si passa ai pesi ottimi. La prima sera
   si investe sempre.

L'avversione al rischio decide quanto pesa il rischio: con 1 il capitale va quasi sempre su due o
tre titoli, quelli con la previsione migliore; con 100 si spalma su una ventina di titoli o più.

## Cosa si confronta

Per ogni fonte di previsioni (ogni modello con le previsioni complete, più la media dei modelli),
ogni finestra (expanding e rolling), ogni avversione al rischio (1, 10, 100), ogni profilo di
commissioni e ogni capitale (1.000 e 10.000 €):

| Nome della strategia | Cosa è |
|----------------------|--------|
| `lstm_expanding_ra10_tiered_1000` | La strategia nuova: modello, finestra, avversione, profilo, capitale |
| `lstm_expanding_top10_1000` | La top 10 attuale sulle stesse previsioni, ribilanciata ogni giorno, con l'1,9‰ |
| `etf_tiered_1000` | L'ETF iShares FTSE MIB Acc (CSMIB) comprato la prima mattina e tenuto |

I profili di commissioni sono `percent` (1,9‰, minimo 1,5 €, massimo 18 €), `flat` (5 € per
eseguito) e `tiered` (8, 7, 6, 5, 4 €, poi 3, 2 e 1,5 €). Il conteggio riparte ogni giorno.

Accanto al backtest, per ogni fonte e per entrambi gli orizzonti:

- **taratura**: le previsioni divise in 10 gruppi uguali, dalla più bassa alla più alta. Per ogni
  gruppo il rendimento medio previsto accanto a quello realizzato, dalla chiusura (ciò che il
  modello prevede) e dall'apertura del giorno dopo (il prezzo a cui compriamo). Se il modello è
  ben tarato le due colonne crescono insieme; la differenza tra chiusura e apertura è la parte del
  movimento che avviene di notte, prima che si possa comprare;
- **segnali**: quante previsioni superano lo 0,58% (il costo di andata e ritorno), quante volte il
  titolo poi sale davvero più dei costi dall'apertura, e il rendimento medio netto. Anno per anno.

Una cosa da guardare: la regola "si cambia solo se conviene" si fida delle previsioni. Se un
modello prevede rendimenti troppo grandi rispetto a quelli realizzati (lo dice la taratura), il
guadagno previsto sembra sempre più grande dei costi e la strategia scambia troppo. Su dati
casuali, con avversione 1, scambia ogni giorno e perde quasi tutto; con avversione 100 quasi non
scambia. Questo è il motivo per cui l'avversione al rischio si sceglie sul periodo di scelta.

## Sul Mac

L'ETF CSMIB va scaricato una volta (le azioni già scaricate restano come sono):

```bash
uv run python scripts/download_data.py --etfs-only   # MIBA e CSMIB, sigillati come le azioni
uv run python scripts/prepare_data.py                # copia gli ETF nei dati di sviluppo
uv run python scripts/run_allocation.py              # periodo di scelta, 2012-2021
```

Senza l'ETF lo script gira lo stesso e lo segnala. Un modello senza previsioni complete viene
saltato con un messaggio; per provarne solo alcuni c'è `--models lstm gru`, per una finestra sola
`--windows expanding`. Il tempo va soprattutto nell'ottimizzatore: su dati finti con 200 titoli
servono circa 2 minuti per fonte e finestra, quindi mezz'ora o meno con tutti i modelli.

I risultati vanno in `artifacts/backtests/allocation/choice/`:

| File | Contenuto |
|------|-----------|
| `trading_metrics.csv` | Una riga per strategia: valore finale, CAGR, Sharpe, drawdown, commissioni, tasse, giorni con ordini |
| `equity.csv`, `annual_returns.csv` | Valore giorno per giorno e rendimento anno per anno |
| `forecast_metrics.csv` | IC e accuratezza direzionale per fonte, finestra e orizzonte |
| `calibration.csv`, `signals.csv` | Taratura e segnali, come sopra |
| `sources.json` | Anni e cartelle delle previsioni usate |

## Esito con la previsione a 1 giorno (8 dicembre 2026)

Sul 2012-2021 nessuna strategia mostra un vantaggio che venga dalle previsioni:

- con avversione 100 e 10.000 € la mediana è 32.252 €, contro 22.829 € dell'ETF, ma con ordini in
  10 giorni su 10 anni: in pratica un paniere comprato nel 2012 e tenuto. Gli stessi 68 titoli a
  pesi uguali, comprati nel 2012 e tenuti, senza costi, arrivano a 36.575 €. L'universo è fatto dei
  titoli quotati oggi, sopravvissuti fino a oggi; l'ETF contiene anche quelli usciti dal listino.
  Per questo c'è ora il riferimento `equal_weight`, sugli stessi titoli;
- il risultato migliore (1.000 € che diventano 14.222 €) sono due titoli al 50% con 5 cambi in
  10 anni: una coppia a caso fa più di 7 volte in un caso su 10, e le combinazioni provate sono 216;
- dalla chiusura i modelli ordinano bene i titoli (il decimo migliore rende dallo 0,1 allo 0,35% al
  giorno più del peggiore), ma dall'apertura del giorno dopo tutti i decimi rendono meno di zero:
  il movimento previsto avviene di notte, prima che si possa comprare. Il decimo con le previsioni
  più alte rende meno del nono, e i modelli prevedono rendimenti 2-3 volte più grandi del vero;
- la top 10 ribilanciata ogni giorno perde quasi tutto con ogni modello.

## Prova con la previsione a 5 giorni

Ora decide la previsione a 5 giorni (`allocation.horizon_days: 5`) e quella a 1 giorno è solo
misurata. I costi di andata e ritorno sono gli stessi, ma il movimento è più ampio e la notte persa
è una su cinque. Il rischio è la varianza sui 5 giorni (covarianza giornaliera per 5), così le
avversioni 1, 10 e 100 valgono come prima. La top 10 di confronto si ribilancia ogni 5 giorni.

## Esito con la previsione a 5 giorni (8 dicembre 2026)

Va un po' peggio che a 1 giorno. Il riferimento equo, gli stessi titoli a pesi uguali senza costi,
porta 10.000 € a 35.462 € e 1.000 € a 3.546 €. Con 10.000 € lo battono solo il 17% delle strategie
ad avversione 100 (mediana 28.874 €) e quasi nessuna delle altre.

L'unica eccezione è il TFT expanding ad avversione 1, che porta 10.000 € a 45.166 €: metà del
guadagno lordo viene da pochi titoli, i primi due Sesa e Reply, saliti di 22 e 49 volte nel
periodo. Ha pagato 14.500 € di commissioni e Tobin tax, ha perso fino al 69%, e con 1.000 € resta
sotto il riferimento. La taratura del TFT a 5 giorni va al contrario: i titoli che prevede peggio
rendono di più.

Nessuna strategia è stata scelta e la verifica sul 2022-2024 non è stata usata: le previsioni
attuali non hanno un vantaggio che sopravviva ai costi. Lo script resta per i modelli futuri.

## Dopo la scelta

Si sceglie sul periodo 2012-2021 la combinazione di modello, finestra e avversione al rischio,
guardando il backtest netto di tutti e tre i profili e di entrambi i capitali. La si scrive in
`configs/default.yaml`:

```yaml
allocation:
  chosen: {model: lstm, window: expanding, risk_aversion: 10}
```

e la si verifica, senza ritocchi, sul 2022-2024:

```bash
uv run python scripts/run_allocation.py --check
```

Il controllo scrive in `artifacts/backtests/allocation/check/` anche gli ordini di ogni strategia
e un grafico per capitale. L'holdout resta chiuso fino all'incremento 13.

## Cosa resta fuori

- Stop loss (obbligatorio) ed eventuale take profit: incremento 31, con la sua intervista.
- Il modello del gap tra apertura e chiusura precedente: incremento 32, dopo l'ok a cambiare la
  regola "i modelli usano solo la chiusura".
- La pipeline giornaliera (`live.py`) usa ancora la strategia di prova dell'incremento 28: la
  strategia nuova ci entra solo dopo la verifica.

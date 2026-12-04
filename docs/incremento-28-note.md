# Incremento 28: strategia di prova con un ETF sul FTSE MIB

La pipeline di trading ([incremento 14](incremento-14-note.md)) prova ora una strategia semplice e
poco costosa: compra un ETF sul FTSE MIB con tutto il capitale e lo tiene. Serve solo a mettere
alla prova proposte, conferma, ordini e controlli; la strategia vera si sceglie a parte. Le
scelte sono nel [registro delle decisioni](decisioni.md) (sezione "Strategia di prova: ETF sul
FTSE MIB").

## Perché un ETF

Con 1.000 € contano soprattutto i costi. Directa prende almeno 1,50 € a ordine: il momentum
ogni 5 sedute su 10 titoli da 100 € costerebbe circa il 16% l'anno di commissioni e Tobin tax.
Un ETF comprato una volta costa un ordine (circa 1,90 € su 1.000 €) e non paga la Tobin tax.

L'ETF è l'Amundi FTSE MIB UCITS ETF Acc (MIBA, FR0014002H76): accumula i dividendi, quindi non
c'è nulla da reinvestire, e la quota da circa 16 € permette di investire quasi tutto il capitale.

## Cosa cambia nel codice

| Dove | Cosa |
|------|------|
| `data.etfs` | ETF scaricati da Yahoo accanto alle azioni, in `etf.parquet`, sigillati come le azioni: copia completa in `data/holdout/etf_full.parquet`, sviluppo fino al 18 dicembre 2024. Nessuna pulizia |
| `live.strategy: buy_and_hold`, `live.hold` | Punteggio solo ai titoli di `hold`, quindi entrano una volta e non escono mai. Con un solo titolo il budget è tutto il capitale. `momentum` resta disponibile |
| `live.capital_eur: 1000` | Capitale massimo gestito |
| Costi | Gli ETF non pagano la Tobin tax: nel piano, nel broker simulato, nei controlli e nel backtest di riferimento |
| Controlli | Il limite sull'1% del volume medio non vale per gli ETF; un ETF è acquistabile in ogni seduta in cui ha un prezzo |

Con `buy_and_hold` il controllo ogni 5 sedute non vende nulla: compra solo ciò che manca, per
esempio dopo un ordine non eseguito perché l'apertura era oltre il limite.

## Sul Mac

Le azioni già scaricate restano come sono: basta aggiungere l'ETF e rifare la preparazione.

```bash
uv run python scripts/download_data.py --etfs-only     # solo MIBA.MI, sigillato come le azioni
uv run python scripts/prepare_data.py                  # copia l'ETF nei dati di sviluppo
uv run python scripts/live.py replay --start 2022-01-03 --end 2024-12-18
```

Il replay parte dal 2022 perché MIBA è quotato dal 19 aprile 2021. Deve comprare l'ETF la prima
sera, con l'ordine eseguito all'apertura del giorno dopo, e poi non fare più nulla. Se i dati
dell'ETF mancano, la pipeline lo dice e indica i due comandi qui sopra.

Prima degli ordini veri (incremento 16) va controllato con `check-directa` che il codice Directa
dell'ETF sia `MIBA`: gli ETF stanno in una tabella di Darwin diversa da quella delle azioni.

## Da decidere

I limiti di sicurezza sono ancora tarati su 10.000 € (1.500 € per ordine, 10.000 € al giorno).
Con l'ETF l'ordine è uno solo da circa 1.000 €: proposta da confermare, 1.200 € per ordine
(l'ETF intero anche cresciuto del 20%) e 2.400 € al giorno.

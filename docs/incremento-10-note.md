# Incremento 10: BOCPD come filtro di regime

Le scelte sono nel [registro delle decisioni](decisioni.md), i parametri nella sezione
`regime_filter` di [default.yaml](../configs/default.yaml).

## Cosa fa

Il filtro non sceglie titoli. Ogni sera decide solo se la strategia resta sul mercato o esce,
e vale per la classifica di qualunque modello o combinazione.

1. **Regimi.** Il BOCPD (Bayesian Online Changepoint Detection, Adams e MacKay 2007) legge un
   rendimento al giorno della serie osservata (il FTSE MIB) e aggiorna la probabilità di ogni
   durata del regime in corso. Dentro un regime i rendimenti sono gaussiani con media e varianza
   ignote (prior Normale-Gamma inversa debole), e ogni giorno può iniziare un regime nuovo con
   probabilità 1/250. Da questa distribuzione escono la volatilità e il rendimento medio attesi
   del regime corrente, e la probabilità che il regime sia iniziato da pochi giorni.
2. **Stress.** Una regola trasforma i regimi in un sì o no:
   - `volatility` (proposta): la volatilità del regime supera 1,5 volte la volatilità storica
     dell'indice calcolata fino a quel giorno;
   - `trend`: il rendimento medio del regime è negativo;
   - `changepoint`: con probabilità oltre 0,5 il regime è iniziato da al massimo 20 giorni.
   Dopo un'uscita si resta fuori almeno 5 giorni di borsa. Nei primi 250 giorni della serie non
   c'è mai stress.
3. **Azione.** Con `cash` (proposta) nei giorni di stress la classifica è vuota: il motore vende
   tutto all'apertura successiva e non compra finché lo stress non finisce. I giorni in cui lo
   stress inizia o finisce diventano giorni di ribilanciamento, quindi anche la strategia a 5
   giorni reagisce la mattina dopo. Le alternative sono `freeze` (nessun ribilanciamento, le
   posizioni restano) e `reduce` (restano solo i primi 5 titoli).

## Niente sguardi in avanti, niente addestramento

Il BOCPD è online: lo stato del giorno t dipende solo dai rendimenti fino alla chiusura di t, e
il motore agisce all'apertura di t+1, come per i punteggi dei modelli. Non ha parametri stimati
sui dati, quindi non c'è un fold da addestrare: gira una volta dal 2007 al 2024. I test
controllano che tagliare i dati dopo t non cambi nulla fino a t, e che il calcolo coincida con la
ricorsione del libro di testo.

## Come si usa

Il filtro si innesta in `simulate` senza toccare il motore:

```python
from forest.regime.config import load_regime_filter
from forest.regime.filter import apply_regime_filter, regime_stress

rf = load_regime_filter()  # sezione regime_filter
stress = regime_stress(benchmark, panel, rf)  # True = fuori mercato, sulle date del panel
scores, rebalance = apply_regime_filter(scores, rebalance, stress, rf, panel.tradable)
result = simulate(panel, scores, rebalance, cfg.backtest, start, end)
```

`regime_stress(..., trigger="trend")` confronta le regole senza cambiare la configurazione.

In locale, sui dati di sviluppo (circa un minuto sulla CPU del Mac, senza torch):

```bash
uv run python scripts/run_regime_filter.py                              # regimi e filtro sul momentum
uv run python scripts/run_regime_filter.py --actions cash freeze reduce # confronta anche le azioni
```

Scrive in `artifacts/backtests/regime_filter/`:

- `regime.png`: indice con i periodi fuori mercato, volatilità del regime contro la soglia,
  probabilità di un cambio recente;
- `regime_signals.csv`: tutti i segnali giorno per giorno;
- `stress_stats.csv` e `stress_spells.csv`: quota di giorni fuori, uscite, durata di ogni uscita;
- `trading_metrics.csv`, `annual_returns.csv`, `equity.csv` e `equity_momentum_h*.png`: il
  momentum con e senza filtro, per ogni regola.

Il filtro sulle previsioni dei modelli e sulle combinazioni gira nell'incremento 11, con le
stesse due funzioni.

## Velocità

L'algoritmo è vettorizzato con numpy sulle durate dei regimi (e sulle serie, se più di una):
l'indice su 18 anni richiede meno di un secondo. Le durate oltre 1.000 giorni sono accorpate
nell'ultima casella, che tiene le statistiche degli ultimi 1.000 rendimenti: serve solo a
limitare il calcolo. Un BOCPD per ognuno di 200 titoli richiederebbe circa mezzo minuto.

## Da leggere con cautela

- La regola `trend` cambia stato spesso, perché il rendimento medio di un regime giovane è
  rumoroso: sui dati sintetici dei test esce dal mercato decine di volte e paga molte
  commissioni.
- Un filtro di volatilità esce dopo che il crollo è iniziato e rientra quando la volatilità
  scende, quindi può perdere parte del rimbalzo.
- Le soglie (1,5 volte, 0,5, 5 giorni) sono proposte a priori. Sceglierle guardando i risultati
  del 2012-2024 sarebbe un adattamento ai dati di sviluppo: va fatto al massimo una volta, e
  l'holdout dirà se regge.

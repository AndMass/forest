# Istruzioni per Claude

forest è uno strumento di trading azionario su Borsa Italiana (Euronext Milan) basato su modelli
predittivi. L'utente scrive in italiano: rispondi in italiano.

## Prima di iniziare

- Leggi [README.md](README.md) per la roadmap e lo stato degli incrementi.
- Leggi [docs/decisioni.md](docs/decisioni.md): le decisioni con stato **confermata** valgono
  così come sono e non si ridiscutono. Per cambiarne una chiedi all'utente.
- Tutti i parametri sono in [configs/default.yaml](configs/default.yaml). Non scriverli nel codice.

## Metodo di lavoro

- Prima di un nuovo incremento fai una breve intervista all'utente per chiarire gli obiettivi.
- Lavora a incrementi piccoli: un incremento, un branch, una PR. Si passa al successivo solo
  dopo che l'utente ha approvato la PR.
- Ogni decisione chiave va verificata esplicitamente con l'utente. Registrala in
  `docs/decisioni.md` (prima **da confermare**, poi **confermata**) e in `configs/default.yaml`.
- A fine incremento aggiorna la colonna Stato della roadmap nel README.

## Regole fisse

- **Holdout sigillato.** I dati dal 2025-01-01 in poi vanno in `data/holdout/`, separati dai dati
  di sviluppo da un gap di 5 giorni. Nessun codice di sviluppo, training o backtest li legge: si
  aprono solo nell'incremento 13, dopo l'approvazione esplicita dell'utente. Il codice di
  sviluppo legge i dati con `forest.data.prepare.load_development`, che rifiuta date oltre il
  limite; `load_holdout` funziona solo con `FOREST_UNSEAL_HOLDOUT=1`.
- `data/` e `artifacts/` non si versionano: si rigenerano con gli script.
- Niente chiavi, password o token nel repository.

## Ambiente

- Mac M2 Pro con 16 GB di memoria unificata: l'acceleratore è MPS (`compute.device: auto`).
- Python 3.11 in `.venv`: `source .venv/bin/activate`.
- NeuralProphet 0.9 impone numpy < 2, pandas < 3, pyarrow < 25 e Python ≤ 3.12. Non alzare
  questi limiti senza averlo verificato.

## Comandi

```bash
python scripts/check_env.py                 # librerie e acceleratore
python scripts/download_data.py             # download e sigillo dell'holdout
python scripts/prepare_data.py --charts     # pulizia dello sviluppo e report
python scripts/run_baselines.py             # backtest delle strategie di riferimento
python scripts/benchmark_device.py          # cpu o mps per LSTM e GRU, pochi secondi
python scripts/run_model.py --model lstm    # training walk-forward e backtest (anche --model gru)
python scripts/benchmark_deepar.py          # cpu o mps per DeepAR, meno di un minuto
python scripts/run_model.py --model deepar  # DeepAR: una rete per fold per entrambi gli orizzonti
python scripts/run_regime_filter.py         # regimi BOCPD e filtro sul momentum
python scripts/run_combinations.py          # media, stacking e filtro BOCPD sulle previsioni salvate
pytest                                      # test
ruff check . && ruff format --check .      # lint, come nella CI
```

La CI di GitHub installa solo `.[dev]`: i test devono girare senza torch e senza rete.
Per il download usa dati finti o mock di yfinance nei test.

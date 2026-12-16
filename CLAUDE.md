# Istruzioni per Claude
# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

## Il progetto
forest è uno strumento di trading azionario su Borsa Italiana (Euronext Milan) basato su modelli
predittivi. L'utente scrive in italiano: rispondi in italiano.

## Prima di iniziare

- Leggi [README.md](README.md) per la roadmap e lo stato degli incrementi.
- Leggi [docs/decisioni.md](docs/decisioni.md): le decisioni con stato **confermata** valgono
  così come sono e non si ridiscutono. Per cambiarne una chiedi all'utente.
- Tutti i parametri sono in [configs/default.yaml](configs/default.yaml). Non scriverli nel codice.
- I test non devono impedire di cambiare un'impostazione: fanno i conti con la copia fissa
  [tests/config.yaml](tests/config.yaml) (vedi `tests/conftest.py`) e di `default.yaml`
  controllano solo che sia valido. Non scrivere test che confrontano `default.yaml` con valori
  fissi.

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
- **Soldi veri solo con l'ok dell'utente.** Nessun ordine reale finché l'utente non lo conferma
  esplicitamente, e non prima della validazione sull'holdout. Mai ordini reali dal cloud: Directa
  si raggiunge solo da Darwin sul Mac dell'utente. La modalità predefinita è `live.mode: paper`.

## Ambiente

- Mac M2 Pro con 16 GB di memoria unificata: l'acceleratore è MPS (`compute.device: auto`).
- Ambiente gestito con uv: Python 3.12 in `.python-version`, librerie bloccate in `uv.lock`
  (versionato). `uv sync` crea `.venv`; i comandi si lanciano con `uv run`, senza attivarla.
  Dopo ogni modifica alle dipendenze in `pyproject.toml` lancia `uv lock` e versiona `uv.lock`.
- Dipendenze in tre gruppi: `dev` (pytest, ruff), `models` (torch & co.) e `analysis`
  (statsmodels, arch, solo per `scripts/check_time_series.py`), installati tutti di default. Nel cloud usa `export UV_NO_GROUP=models`: i test non richiedono torch, e torch
  per Linux scarica gigabyte di librerie CUDA.
- NeuralProphet 0.9 impone numpy < 2, pandas < 3, pyarrow < 25 e Python ≤ 3.12. Non alzare
  questi limiti senza averlo verificato.

## Comandi

```bash
uv sync                                              # ambiente da uv.lock (nel cloud: UV_NO_GROUP=models)
uv run python scripts/check_env.py                   # librerie e acceleratore
uv run python scripts/download_data.py               # download e sigillo dell'holdout
uv run python scripts/download_data.py --etfs-only   # solo gli ETF di data.etfs, azioni già sigillate
uv run python scripts/prepare_data.py --charts       # pulizia dello sviluppo e report
uv run python scripts/run_baselines.py               # backtest delle strategie di riferimento
uv run python scripts/benchmark_device.py            # cpu o mps per LSTM e GRU, pochi secondi
uv run python scripts/run_model.py --model lstm      # training walk-forward e backtest (anche --model gru)
uv run python scripts/benchmark_deepar.py            # cpu o mps per DeepAR, meno di un minuto
uv run python scripts/run_model.py --model deepar    # DeepAR: una rete per fold per entrambi gli orizzonti
uv run python scripts/tune_model.py --model lstm     # ricerca degli iperparametri con Optuna (anche gru, neuralprophet, deepar e tft)
uv run python scripts/compare_variant.py --model lstm --set readout=attention  # variante di architettura contro l'attuale
uv run python scripts/compare_variant.py --model lstm --set joint_horizons=true --horizons 5 10  # anche sull'orizzonte a 10 giorni
uv run python scripts/screen_features.py             # filtro rapido delle feature, senza reti
uv run python scripts/compare_variant.py --model lstm --set "features=[volatility,momentum]"  # feature in ingresso contro l'attuale
uv run python scripts/compare_variant.py --model neuralprophet --set "features=[gap]"  # lo stesso per gli altri modelli
uv run python scripts/run_regime_filter.py           # regimi BOCPD e filtro sul momentum
uv run python scripts/run_combinations.py            # media, stacking e filtro BOCPD sulle previsioni salvate
uv run python scripts/run_allocation.py              # capitale ripartito con Markowitz (--check: periodo di verifica)
uv run python scripts/check_time_series.py           # riscrive le prove in docs/serie-storiche.md, senza reti
uv run python scripts/check_open_quality.py          # aperture di Yahoo, gap e intraday, senza reti
uv run python scripts/compare_variant.py --model lstm --set split_return=true  # gap e intraday al posto del rendimento
uv run python scripts/live.py replay --start 2022-01-03 --end 2024-12-18  # pipeline di trading simulata
uv run python scripts/live.py check-directa          # conto Directa da Darwin, sola lettura (solo sul Mac)
uv run pytest                                        # test
uv run ruff check . && uv run ruff format --check .  # lint, come nella CI
```

La CI di GitHub installa solo il gruppo `dev` (`UV_NO_GROUP=models`): i test devono girare
senza torch e senza rete.
Per il download usa dati finti o mock di yfinance nei test.

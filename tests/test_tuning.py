"""Hyperparameter search (increment 19): folds, validation IC, Optuna study and script.

The Optuna tests are skipped without optuna (CI installs only the dev group)."""

import importlib.util
import sys
import types
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from forest.backtest.forecasters import RandomWalk
from forest.backtest.panel import future_price
from forest.config import ConfigError, load_config, validate
from forest.tuning import (
    candidates,
    current_params,
    rerun_seeds,
    search,
    summary,
    tuning_folds,
    validation_ic,
    validation_scores,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def cfg():
    return load_config()


class Oracle(RandomWalk):
    """Cheats with the full panel, so its ranking is perfect. Records what it is given."""

    name = "oracle"

    def __init__(self, full, target="close_price"):
        self.full = full
        self.target = target
        self.last_seen = []

    def fit(self, history, fold, horizon):
        self.last_seen.append(history.dates[-1])

    def predict(self, history, dates, horizon):
        self.last_seen.append(history.dates[-1])
        self.days = dates
        return future_price(self.full, horizon, self.target).reindex(dates)


def test_folds_have_the_chosen_validation_years(cfg, random_panel):
    panel, _ = random_panel
    folds = tuning_folds(panel.dates, cfg)
    assert [f.val_start.year for f in folds] == [2014, 2018, 2021]
    assert [f.test_year for f in folds] == [2015, 2019, 2022]
    assert {f.window for f in folds} == {"rolling"}


def test_validation_ic_scores_the_validation_year_without_the_test_year(cfg, random_panel):
    panel, _ = random_panel
    fold = tuning_folds(panel.dates, cfg)[1]
    model = Oracle(panel)
    assert validation_ic(lambda: model, panel, fold, 5, "close_price") == pytest.approx(1.0)
    assert max(model.last_seen) == fold.fit_until < fold.test_start
    assert model.days[0] == fold.val_start and model.days[-1] == fold.val_end


def test_validation_ic_measures_the_chosen_target(cfg, random_panel):
    """A model that knows the return from tomorrow's open is perfect only on from_open."""
    panel, _ = random_panel
    fold = tuning_folds(panel.dates, cfg)[1]
    oracle = Oracle(panel, "from_open")
    assert validation_ic(lambda: oracle, panel, fold, 5, "from_open") == pytest.approx(1.0)
    assert validation_ic(lambda: oracle, panel, fold, 5, "close_price") < 0.95


def test_validation_scores_are_keyed_by_validation_year(cfg, random_panel):
    panel, _ = random_panel
    folds = tuning_folds(panel.dates, cfg)
    scores = validation_scores(lambda: Oracle(panel), panel, folds, 5, "close_price")
    assert scores == pytest.approx({2014: 1.0, 2018: 1.0, 2021: 1.0})


def with_tuning(cfg, **changes):
    return replace(cfg, tuning=replace(cfg.tuning, **changes))


def with_lstm_space(cfg, **settings):
    space = {**cfg.tuning.space, "lstm": {**cfg.tuning.space["lstm"], **settings}}
    return with_tuning(cfg, space=space)


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(years=(2010, 2014)), "tuning.years"),
        (dict(years=(2014, 2014)), "tuning.years"),
        (dict(horizon_days=3), "tuning.horizon_days"),
        (dict(window="weekly"), "tuning.window"),
        (dict(extra_seeds=(42, 43)), "tuning.extra_seeds"),
        (dict(method="grid"), "tuning.method"),
        (dict(space={"bocpd": {"hazard": (0.01,)}}), "tuning.space.bocpd"),
    ],
)
def test_bad_tuning_settings_are_rejected(cfg, change, message):
    with pytest.raises(ConfigError, match=message):
        validate(with_tuning(cfg, **change))


@pytest.mark.parametrize(
    "settings, message",
    [
        (dict(hidden_size=(32, 128)), "current value 64"),
        (dict(learning_rate=("3e-4", 0.001)), "like the current one"),
        (dict(dropout=(0.2, 1.5)), "models.lstm.dropout"),
        (dict(momentum=(0.9,)), "not a setting"),
        (dict(loss=("huber", 1.0)), "like the current one"),
    ],
)
def test_bad_search_spaces_are_rejected(cfg, settings, message):
    with pytest.raises(ConfigError, match=message):
        validate(with_lstm_space(cfg, **settings))


@pytest.mark.parametrize(
    "settings, message",
    [
        (dict(ar_layers=(32, 64)), "like the current one"),  # sizes, not lists of sizes
        (dict(ar_layers=((), (0,))), "ar_layers sizes"),
        (dict(ar_layers=((32,),)), "current value"),
    ],
)
def test_bad_neuralprophet_spaces_are_rejected(cfg, settings, message):
    space = {**cfg.tuning.space, "neuralprophet": settings}
    with pytest.raises(ConfigError, match=message):
        validate(with_tuning(cfg, space=space))


@pytest.mark.parametrize(
    "settings, message",
    [
        (dict(cell=("lstm", "rnn")), "models.deepar.cell"),
        (dict(distribution=("normal", 1.0)), "like the current one"),
        (dict(distribution=("student_t",)), "current value normal"),
    ],
)
def test_bad_deepar_spaces_are_rejected(cfg, settings, message):
    space = {**cfg.tuning.space, "deepar": settings}
    with pytest.raises(ConfigError, match=message):
        validate(with_tuning(cfg, space=space))


@pytest.mark.parametrize(
    "settings, message",
    [
        (dict(lstm_layers=(1, 0)), "models.tft: lstm_layers"),
        (dict(hidden_size=(16, 64)), "current value 32"),
        (dict(attention_heads=(2, 0)), "models.tft: lookback_days"),
    ],
)
def test_bad_tft_spaces_are_rejected(cfg, settings, message):
    space = {**cfg.tuning.space, "tft": settings}
    with pytest.raises(ConfigError, match=message):
        validate(with_tuning(cfg, space=space))


def test_layer_sizes_are_read_as_tuples(cfg):
    assert cfg.models.neuralprophet.ar_layers in cfg.tuning.space["neuralprophet"]["ar_layers"]
    assert (32, 32) in cfg.tuning.space["neuralprophet"]["ar_layers"]


# -- Optuna -------------------------------------------------------------------------------


def make_study(path):
    optuna = pytest.importorskip("optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(
        storage=f"sqlite:///{path}",
        study_name="lstm",
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )


def fake_evaluate(calls):
    """Bigger networks score better; the seed moves the score a little."""

    def evaluate(params, seed=42):
        calls.append((params, seed))
        return {2014: params.hidden_size / 1000 + seed / 1e6, 2018: params.num_layers / 1000}

    return evaluate


def complete(study):
    return [t for t in study.get_trials() if t.state.name == "COMPLETE"]


def test_search_starts_from_the_current_configuration_and_resumes(cfg, tmp_path):
    base, space = cfg.models.lstm, cfg.tuning.space["lstm"]
    calls = []
    study = make_study(tmp_path / "study.db")
    search(study, base, space, fake_evaluate(calls), trials=3)
    first = complete(study)[0]
    assert first.params == current_params(base, space)
    assert first.user_attrs["ic_2014"] == pytest.approx(0.064042)
    assert first.value == pytest.approx((0.064042 + 0.002) / 2)
    assert calls[0][0] == base

    resumed = make_study(tmp_path / "study.db")
    search(resumed, base, space, fake_evaluate(calls), trials=5)
    assert len(calls) == 5  # only the 2 missing trials ran
    assert len(complete(resumed)) == 5


def test_an_interrupted_current_configuration_is_queued_again(cfg, tmp_path):
    base, space = cfg.models.lstm, cfg.tuning.space["lstm"]

    def interrupted(params):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        search(make_study(tmp_path / "study.db"), base, space, interrupted, trials=2)
    study = make_study(tmp_path / "study.db")
    search(study, base, space, fake_evaluate([]), trials=2)
    assert complete(study)[0].params == current_params(base, space)


def test_reruns_repeat_the_best_and_the_current_configuration(cfg, tmp_path):
    base, space = cfg.models.lstm, cfg.tuning.space["lstm"]
    study = make_study(tmp_path / "study.db")
    search(study, base, space, fake_evaluate([]), trials=6)
    chosen = candidates(study, base, space, top=2)
    assert any(t.params == current_params(base, space) for t in chosen)

    calls = []
    path = tmp_path / "seeds.csv"
    reruns = rerun_seeds(study, base, space, fake_evaluate(calls), 2, (43, 44), path)
    assert len(calls) == 2 * len(chosen) == len(reruns)
    assert {seed for _, seed in calls} == {43, 44}
    rerun_seeds(study, base, space, fake_evaluate(calls), 2, (43, 44), path)
    assert len(calls) == 2 * len(chosen)  # already saved: nothing repeated

    table = summary(study, base, space, pd.read_csv(path), top=2)
    assert len(table) == len(chosen)
    assert table["semi"].eq(3).all()
    assert table["attuale"].sum() == 1
    assert table["ic_media"].is_monotonic_decreasing


def test_layer_sizes_are_stored_as_text_and_trained_as_tuples(cfg, tmp_path):
    base, space = cfg.models.neuralprophet, cfg.tuning.space["neuralprophet"]
    seen = []

    def evaluate(params, seed=42):
        seen.append(params.ar_layers)
        return {2014: sum(params.ar_layers) / 1000 + seed / 1e6}

    study = make_study(tmp_path / "study.db")
    search(study, base, space, evaluate, trials=4)
    assert complete(study)[0].params["ar_layers"] == "[]"
    assert seen[0] == () and all(isinstance(layers, tuple) for layers in seen)

    path = tmp_path / "seeds.csv"
    reruns = rerun_seeds(study, base, space, evaluate, 1, (43,), path)
    assert all(isinstance(layers, tuple) for layers in seen[4:]) and len(seen) > 4
    table = summary(study, base, space, reruns, top=1)
    assert table["attuale"].sum() == 1
    assert set(table["ar_layers"]) <= {"[]", "[32]", "[32, 32]", "[64, 64]"}


# -- script -------------------------------------------------------------------------------


class FakeNet:
    """Trains nothing, so the script runs without torch; its settings change the ranking."""

    def __init__(self, params, on_epoch):
        self.params, self.on_epoch = params, on_epoch

    def fit(self, history, fold, horizon):
        row = {"epoch": 1, "train_loss": 0.1, "val_loss": 0.1, "seconds": 0.0}
        self.on_epoch({"test_year": fold.test_year, **row})

    def predict(self, history, dates, horizon):
        adj = history.adj_close
        shift = self.params.lookback_days // 20
        return (adj * adj / adj.shift(shift)).reindex(dates)


def tune_model_script(cfg, panel, tmp_path, monkeypatch, model):
    """scripts/tune_model.py on fake data, for `model`, with cfg as its configuration."""
    spec = importlib.util.spec_from_file_location("tune_model", SCRIPTS / "tune_model.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    dev = pd.DataFrame({"date": panel.dates})
    monkeypatch.setattr(script, "load_config", lambda: cfg)
    monkeypatch.setattr(script, "load_development", lambda *_: dev)
    monkeypatch.setattr(script, "load_development_benchmark", lambda *_: None)
    monkeypatch.setattr(script, "build_panel", lambda *_: panel)
    monkeypatch.setattr(script, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["tune_model.py", "--model", model])
    return script


def fake_recurrent(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "forest.models.recurrent",
        types.SimpleNamespace(
            RecurrentForecaster=lambda params, cell, device, seed, on_epoch, horizons, *_: FakeNet(
                params, on_epoch
            )
        ),
    )


def test_tune_model_script_end_to_end(cfg, random_panel, tmp_path, monkeypatch, capsys):
    """The script on fake data with a fake network, so it runs without torch."""
    pytest.importorskip("optuna")
    panel, _ = random_panel
    fake_recurrent(monkeypatch)
    small = with_tuning(cfg, trials=3, top_rerun=1)
    script = tune_model_script(small, panel, tmp_path, monkeypatch, "lstm")

    script.main()
    out = tmp_path / "tuning" / "lstm"
    assert len(pd.read_csv(out / "lstm_trials.csv")) == 3
    assert len(pd.read_csv(out / "lstm_seeds.csv")) >= 2  # best and current, 2 seeds each
    table = pd.read_csv(out / "lstm_summary.csv")
    assert table["attuale"].sum() == 1 and table["semi"].eq(3).all()
    assert "validazione 2018: IC" in capsys.readouterr().out

    for name in ("study.db", "seeds.csv"):  # names before the model prefix
        (out / f"lstm_{name}").rename(out / name)
    script.main()  # resumes from the old files: everything is already there
    assert "prova con seme" not in capsys.readouterr().out
    assert not (out / "study.db").exists() and not (out / "seeds.csv").exists()
    assert len(pd.read_csv(out / "lstm_trials.csv")) == 3

    changed = with_tuning(small, years=(2014, 2018))
    monkeypatch.setattr(script, "load_config", lambda: changed)
    with pytest.raises(SystemExit, match="altri dati, anni"):
        script.main()


def test_tune_model_script_runs_neuralprophet(cfg, random_panel, tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    panel, _ = random_panel
    seen = []

    def fake_neuralprophet(params, device, seed, on_epoch, features):
        seen.append((params.ar_layers, device))
        return FakeNet(params, on_epoch)

    monkeypatch.setitem(
        sys.modules,
        "forest.models.neural_prophet",
        types.SimpleNamespace(NeuralProphetForecaster=fake_neuralprophet),
    )
    small = with_tuning(cfg, trials=3, top_rerun=1)
    tune_model_script(small, panel, tmp_path, monkeypatch, "neuralprophet").main()
    out = tmp_path / "tuning" / "neuralprophet"
    table = pd.read_csv(out / "neuralprophet_summary.csv", keep_default_na=False)
    assert table["attuale"].sum() == 1 and table["semi"].eq(3).all()
    assert table.loc[table["attuale"], "ar_layers"].item() == "[]"
    assert all(isinstance(layers, tuple) and device == "cpu" for layers, device in seen)


def test_tune_model_script_runs_deepar(cfg, random_panel, tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    panel, _ = random_panel
    seen = []

    def fake_deepar(params, pred_len, device, seed, on_epoch, features):
        assert features == cfg.features
        seen.append((params.cell, params.distribution, pred_len))
        return FakeNet(params, on_epoch)

    monkeypatch.setitem(
        sys.modules, "forest.models.deepar", types.SimpleNamespace(DeepARForecaster=fake_deepar)
    )
    small = with_tuning(cfg, trials=3, top_rerun=1)
    tune_model_script(small, panel, tmp_path, monkeypatch, "deepar").main()
    table = pd.read_csv(tmp_path / "tuning" / "deepar" / "deepar_summary.csv")
    assert table["attuale"].sum() == 1 and table["semi"].eq(3).all()
    assert table.loc[table["attuale"], ["cell", "distribution"]].values.tolist() == [
        ["lstm", "normal"]
    ]
    assert {pred_len for *_, pred_len in seen} == {max(cfg.target.horizons_days)}


def test_tune_model_script_runs_tft(cfg, random_panel, tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    panel, _ = random_panel
    seen = []

    def fake_tft(params, pred_len, device, seed, on_epoch, features):
        seen.append((params.lstm_layers, pred_len))
        return FakeNet(params, on_epoch)

    monkeypatch.setitem(
        sys.modules, "forest.models.tft", types.SimpleNamespace(TFTForecaster=fake_tft)
    )
    small = with_tuning(cfg, trials=3, top_rerun=1)
    tune_model_script(small, panel, tmp_path, monkeypatch, "tft").main()
    table = pd.read_csv(tmp_path / "tuning" / "tft" / "tft_summary.csv")
    assert table["attuale"].sum() == 1 and table["semi"].eq(3).all()
    assert table.loc[table["attuale"], "lstm_layers"].item() == 1
    assert {pred_len for _, pred_len in seen} == {max(cfg.target.horizons_days)}


def test_a_resumed_search_draws_new_values(cfg, random_panel, tmp_path, monkeypatch):
    """With the same seed a new process would repeat the random values of the first trials:
    on the Mac trial 2 ran out of memory and would have come back as trial 4."""
    pytest.importorskip("optuna")
    panel, _ = random_panel
    fake_recurrent(monkeypatch)
    for trials in (3, 5):  # interrupted after 3 trials, then resumed
        small = with_tuning(cfg, trials=trials, top_rerun=0)
        tune_model_script(small, panel, tmp_path, monkeypatch, "lstm").main()
    table = pd.read_csv(tmp_path / "tuning" / "lstm" / "lstm_trials.csv")
    drawn = table.filter(like="params_").to_dict("records")
    assert len(drawn) == 5 and drawn[3] != drawn[1] and drawn[4] != drawn[2]

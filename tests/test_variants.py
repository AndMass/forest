"""Architecture variants of LSTM and GRU (increment 20): settings, cache keys, comparison
and script. The networks themselves are tested in test_models_recurrent.py."""

import hashlib
import importlib.util
import json
import sys
import types
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import pytest

from forest.config import ConfigError, load_config, result_settings, validate
from forest.tuning import tuning_folds
from forest.variants import CURRENT, run, summary

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cfg():
    return load_config()


@pytest.mark.parametrize("model", ["lstm", "gru"])
@pytest.mark.parametrize(
    "field, value",
    [
        ("readout", "mean"),
        ("joint_horizons", "yes"),
        ("head_hidden", -1),
        ("residual", "yes"),
        ("bidirectional", "yes"),
        ("features", ("volumes",)),
        ("features", ("momentum", "momentum")),
        ("input_scale", "stock"),
        ("split_return", "yes"),
    ],
)
def test_bad_variant_settings_are_rejected(cfg, model, field, value):
    params = replace(getattr(cfg.models, model), **{field: value})
    with pytest.raises(ConfigError, match=f"models.{model}.{field}"):
        validate(replace(cfg, models=replace(cfg.models, **{model: params})))


@pytest.mark.parametrize("model", ["lstm", "gru"])
def test_bidirectional_and_residual_together_are_rejected(cfg, model):
    params = replace(getattr(cfg.models, model), bidirectional=True, residual=True)
    with pytest.raises(ConfigError, match="bidirectional and residual"):
        validate(replace(cfg, models=replace(cfg.models, **{model: params})))


@pytest.mark.parametrize("model", ["lstm", "gru"])
def test_split_return_with_the_window_scale_is_rejected(cfg, model):
    """The window scale divides the first channel, the whole return, by its deviation."""
    params = replace(getattr(cfg.models, model), split_return=True, input_scale="window")
    with pytest.raises(ConfigError, match="split_return needs input_scale global"):
        validate(replace(cfg, models=replace(cfg.models, **{model: params})))


def test_variants_switched_off_keep_the_cache_keys_of_before(cfg):
    """Caches of run_model.py and tuning studies made before increment 20 stay valid."""
    base = cfg.models.lstm
    variants = (
        *("device", "readout", "joint_horizons", "head_hidden", "residual", "bidirectional"),
        *("features", "input_scale"),  # increment 29
        "split_return",  # increment 39
    )
    before = {k: v for k, v in asdict(base).items() if k not in variants}
    assert result_settings(base) == before
    raw = json.dumps({**before, "seed": 42, "data": "d", "device": "cpu"}, sort_keys=True)
    old_key = hashlib.sha1(raw.encode()).hexdigest()[:10]
    run_model = load_script("run_model")
    assert run_model.settings_key(base, 42, "d", "cpu") == old_key

    changes = (
        dict(readout="attention"),
        dict(joint_horizons=True),
        dict(head_hidden=64),
        dict(residual=True),
        dict(bidirectional=True),
        dict(features=("volatility",)),
        dict(input_scale="window"),
        dict(split_return=True),
    )
    for change in changes:
        variant = replace(base, **change)
        assert result_settings(variant).items() >= change.items()
        assert run_model.settings_key(variant, 42, "d", "cpu") != old_key


def test_feature_windows_enter_the_cache_key_only_with_features(cfg):
    base = cfg.models.lstm
    assert result_settings(base, cfg.features) == result_settings(base)
    on = replace(base, features=("volatility",))
    windows = result_settings(on, cfg.features)["feature_windows"]
    assert set(windows) == {"volatility_days", "momentum_days", "volume_days"}
    longer = replace(cfg.features, volatility_days=cfg.features.volatility_days + 1)
    assert result_settings(on, longer) != result_settings(on, cfg.features)


def fake_evaluate(calls):
    """The attention variant scores 0.01 more; the seed moves the score a little."""

    def evaluate(params, seed, fold, horizon):
        calls.append((params.readout, horizon, seed, fold.val_start.year))
        return 0.02 + 0.01 * (params.readout == "attention") + (seed - 43) / 1000

    return evaluate


def test_run_trains_each_settings_horizon_seed_and_year_once(cfg, random_panel, tmp_path):
    panel, _ = random_panel
    folds = tuning_folds(panel.dates, cfg)
    base = cfg.models.lstm
    attention = replace(base, readout="attention")
    settings = {(CURRENT, 5): ("k0", base), ("readout=attention", 5): ("k1", attention)}
    path, calls = tmp_path / "results.csv", []
    results = run(fake_evaluate(calls), settings, (42, 43, 44), folds, path, lambda _: None)
    assert len(calls) == len(results) == 2 * 3 * 3
    assert set(results["year"]) == {2014, 2018, 2021}

    run(fake_evaluate(calls), settings, (42, 43, 44), folds, path, lambda _: None)
    assert len(calls) == 18  # resumed: nothing repeated

    other = {
        (CURRENT, 5): ("k0", base),
        ("readout=x", 5): ("k2", attention),
        (CURRENT, 1): ("k3", base),
    }
    run(fake_evaluate(calls), other, (42, 43, 44), folds, path, lambda _: None)
    assert len(calls) == 36  # the current configuration on horizon 5 is not trained again
    assert {h for _, h, _, _ in calls[18:]} == {1, 5}
    assert len(pd.read_csv(path)) == 36


def test_run_reuses_results_saved_before_the_horizon_column(cfg, random_panel, tmp_path):
    """results.csv written by increment 20 has no horizon column: its rows still count."""
    panel, _ = random_panel
    folds = tuning_folds(panel.dates, cfg)
    path = tmp_path / "results.csv"
    old = [
        {"key": "k0", "label": CURRENT, "seed": 42, "year": y, "ic": 0.02, "minutes": 1.0}
        for y in (2014, 2018, 2021)
    ]
    pd.DataFrame(old).to_csv(path, index=False)
    calls = []
    run(fake_evaluate(calls), {(CURRENT, 5): ("k0", cfg.models.lstm)}, (42,), folds, path)
    assert calls == []


def test_summary_compares_each_horizon_with_the_current_configuration():
    rows = [
        {"key": f"{key}{h}", "seed": seed, "year": year, "ic": ic + h / 100 + (seed - 43) / 1000}
        for key, ic in (("now", 0.02), ("big", 0.03), ("small", 0.0205), ("worse", 0.017))
        for h in (1, 5)
        for seed in (42, 43, 44)
        for year in (2014, 2018)
    ]
    keys = {(label, h): f"{label}{h}" for label in ("big", "small", "worse") for h in (1, 5)}
    keys = {(CURRENT, 1): "now1", (CURRENT, 5): "now5", **keys}
    table = summary(pd.DataFrame(rows), keys).set_index(["variante", "orizzonte"])
    assert table.loc[("big", 5), "ic_media"] == pytest.approx(0.08)
    assert table.loc[("big", 1), "ic_dev_std"] == pytest.approx((2 / 3) ** 0.5 / 1000)
    assert table.loc[("big", 1), "guadagno"] == pytest.approx(0.01)
    assert table["semi"].eq(3).all()
    # 0.0005 is within the seed noise (0.0008): no win, no loss; 0.003 below is a loss
    assert table.loc[(slice(None), 5), "vince"].tolist() == [False, True, False, False]
    assert table.loc[(slice(None), 5), "non_perde"].tolist() == [False, True, True, False]


def compare_variant_script(cfg, panel, tmp_path, monkeypatch):
    """scripts/compare_variant.py on fake data, with cfg as its configuration."""
    script = load_script("compare_variant")
    dev = pd.DataFrame({"date": panel.dates})
    monkeypatch.setattr(script, "load_config", lambda: cfg)
    monkeypatch.setattr(script, "load_development", lambda *_: dev)
    monkeypatch.setattr(script, "load_development_benchmark", lambda *_: None)
    monkeypatch.setattr(script, "build_panel", lambda *_: panel)
    monkeypatch.setattr(script, "ARTIFACTS_DIR", tmp_path)
    return script


def test_compare_variant_script_end_to_end(cfg, random_panel, tmp_path, monkeypatch, capsys):
    """The script on fake data with a fake network, so it runs without torch."""
    panel, _ = random_panel
    built = []

    class FakeRecurrent:
        def __init__(
            self, params, cell, device, seed, on_epoch, horizons, network_dir, features, target
        ):
            self.params, self.on_epoch = params, on_epoch
            built.append((horizons, network_dir))

        def fit(self, history, fold, horizon):
            row = {"epoch": 1, "train_loss": 0.1, "val_loss": 0.1, "seconds": 0.0}
            self.on_epoch({"test_year": fold.test_year, **row})

        def predict(self, history, dates, horizon):
            adj = history.adj_close
            if self.params.readout == "attention":  # sees the future: a perfect ranking
                return adj.shift(-horizon).reindex(dates)
            return (adj * adj / adj.shift(1)).reindex(dates)  # yesterday's move: no skill

    monkeypatch.setitem(
        sys.modules,
        "forest.models.recurrent",
        types.SimpleNamespace(RecurrentForecaster=FakeRecurrent),
    )
    script = compare_variant_script(cfg, panel, tmp_path, monkeypatch)
    argv = ["compare_variant.py", "--model", "lstm", "--set", "readout=attention"]
    monkeypatch.setattr(sys, "argv", argv)

    script.main()
    out = tmp_path / "variants" / "lstm"
    assert len(pd.read_csv(out / "lstm_results.csv")) == 2 * 3 * 3
    table = pd.read_csv(out / "lstm_summary_readout-attention.csv").set_index("variante")
    assert table.loc["readout=attention", "orizzonte"] == 5
    assert table.loc["readout=attention", "ic_media"] == pytest.approx(1.0)
    assert table.loc["readout=attention", "vince"]
    assert "validazione 2018: IC" in capsys.readouterr().out
    assert built[0][0] == cfg.target.horizons_days

    (out / "lstm_results.csv").rename(out / "results.csv")  # name before the model prefix
    trained = len(built)
    script.main()  # resumes from the old file: everything is already there
    assert len(built) == trained and not (out / "results.csv").exists()
    assert len(pd.read_csv(out / "lstm_results.csv")) == 18

    joint = ["--set", "joint_horizons=true", "--horizons", "1", "5"]
    monkeypatch.setattr(sys, "argv", [*argv[:3], *joint])
    script.main()  # the current configuration on horizon 5 is already there
    assert len(pd.read_csv(out / "lstm_results.csv")) == 18 + 3 * 9
    table = pd.read_csv(out / "lstm_summary_joint-horizons-true.csv")
    assert sorted(table["orizzonte"]) == [1, 1, 5, 5]
    assert table.loc[table["variante"] != "attuale", "non_perde"].all()  # same predictions
    shared = [d for _, d in built[-18:]]  # the variant on both horizons: same networks
    assert {d.parent for d in shared} == {out / "networks" / shared[0].parent.name}
    assert {d.name for d in shared} == {"seed42", "seed43", "seed44"}

    for bad, error in (("readout=last", SystemExit), ("readout=mean", ConfigError)):
        monkeypatch.setattr(sys, "argv", [*argv[:-1], bad])
        with pytest.raises(error):
            script.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--horizons", "3"])
    with pytest.raises(SystemExit, match="Orizzonti"):
        script.main()

    assert 150 not in cfg.tuning.space["lstm"]["lookback_days"]
    monkeypatch.setattr(sys, "argv", [*argv[:-1], "lookback_days=150"])  # outside the space
    script.main()
    assert (out / "lstm_summary_lookback-days-150.csv").exists()


def test_neuralprophet_without_features_keeps_its_cache_keys(cfg):
    """Increment 33: the caches and tuning studies of NeuralProphet made before stay valid."""
    base = cfg.models.neuralprophet
    before = {k: v for k, v in asdict(base).items() if k not in ("device", "features")}
    assert result_settings(base, cfg.features) == before
    on = result_settings(replace(base, features=("gap",)), cfg.features)
    assert on["features"] == ("gap",) and "feature_windows" in on


def test_compare_variant_script_runs_neuralprophet(cfg, random_panel, tmp_path, monkeypatch):
    panel, _ = random_panel
    built = []

    class FakeNeuralProphet:
        def __init__(self, params, device, seed, on_epoch, features, target):
            self.params = params
            built.append((params.features, device, features))

        def fit(self, history, fold, horizon):
            pass

        def predict(self, history, dates, horizon):
            adj = history.adj_close
            if self.params.features:  # sees the future: a perfect ranking
                return adj.shift(-horizon).reindex(dates)
            return (adj * adj / adj.shift(1)).reindex(dates)

    monkeypatch.setitem(
        sys.modules,
        "forest.models.neural_prophet",
        types.SimpleNamespace(NeuralProphetForecaster=FakeNeuralProphet),
    )
    script = compare_variant_script(cfg, panel, tmp_path, monkeypatch)
    argv = ["compare_variant.py", "--model", "neuralprophet", "--set", "features=[gap]"]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    out = tmp_path / "variants" / "neuralprophet"
    table = pd.read_csv(out / "neuralprophet_summary_features-gap-.csv").set_index("variante")
    assert table.loc["features=[gap]", "vince"]
    assert len(pd.read_csv(out / "neuralprophet_results.csv")) == 2 * 3 * 3
    assert {(tuple(f), d) for f, d, _ in built} == {((), "cpu"), (("gap",), "cpu")}
    assert all(fe == cfg.features for *_, fe in built)


def test_deepar_without_features_keeps_its_cache_keys(cfg):
    """Increment 34: the networks, caches and tuning studies of DeepAR made before stay valid."""
    base = cfg.models.deepar
    before = {k: v for k, v in asdict(base).items() if k not in ("device", "features")}
    before = {k: v for k, v in before.items() if k not in ("cell", "distribution")}
    assert result_settings(base, cfg.features) == before
    on = result_settings(replace(base, features=("relative_return",)), cfg.features)
    assert on["features"] == ("relative_return",) and "feature_windows" in on


def test_compare_variant_script_runs_deepar(cfg, random_panel, tmp_path, monkeypatch):
    panel, _ = random_panel
    built = []

    class FakeDeepAR:
        def __init__(self, params, pred_len, device, seed, on_epoch, features, target):
            self.params = params
            built.append((params.features, pred_len, features))

        def fit(self, history, fold, horizon):
            pass

        def predict(self, history, dates, horizon):
            adj = history.adj_close
            if self.params.features:  # sees the future: a perfect ranking
                return adj.shift(-horizon).reindex(dates)
            return (adj * adj / adj.shift(1)).reindex(dates)

    monkeypatch.setitem(
        sys.modules, "forest.models.deepar", types.SimpleNamespace(DeepARForecaster=FakeDeepAR)
    )
    script = compare_variant_script(cfg, panel, tmp_path, monkeypatch)
    argv = ["compare_variant.py", "--model", "deepar", "--set", "features=[relative_return]"]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    out = tmp_path / "variants" / "deepar"
    table = pd.read_csv(out / "deepar_summary_features-relative-return-.csv")
    assert table.set_index("variante").loc["features=[relative_return]", "vince"]
    assert len(pd.read_csv(out / "deepar_results.csv")) == 2 * 3 * 3
    horizon = max(cfg.target.horizons_days)
    assert {(tuple(f), h) for f, h, _ in built} == {((), horizon), (("relative_return",), horizon)}
    assert all(fe == cfg.features for *_, fe in built)

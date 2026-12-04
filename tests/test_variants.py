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
def test_unknown_readout_is_rejected(cfg, model):
    params = replace(getattr(cfg.models, model), readout="mean")
    with pytest.raises(ConfigError, match=f"models.{model}.readout"):
        validate(replace(cfg, models=replace(cfg.models, **{model: params})))


def test_a_variant_switched_off_keeps_the_cache_keys_of_before(cfg):
    """Caches of run_model.py and tuning studies made before increment 20 stay valid."""
    base = cfg.models.lstm
    before = {k: v for k, v in asdict(base).items() if k not in ("device", "readout")}
    assert result_settings(base) == before
    raw = json.dumps({**before, "seed": 42, "data": "d", "device": "cpu"}, sort_keys=True)
    old_key = hashlib.sha1(raw.encode()).hexdigest()[:10]
    run_model = load_script("run_model")
    assert run_model.settings_key(base, 42, "d", "cpu") == old_key

    attention = replace(base, readout="attention")
    assert result_settings(attention)["readout"] == "attention"
    assert run_model.settings_key(attention, 42, "d", "cpu") != old_key


def fake_evaluate(calls):
    """The attention variant scores 0.01 more; the seed moves the score a little."""

    def evaluate(params, seed, fold):
        calls.append((params.readout, seed, fold.val_start.year))
        return 0.02 + 0.01 * (params.readout == "attention") + (seed - 43) / 1000

    return evaluate


def test_run_trains_each_settings_seed_and_year_once(cfg, random_panel, tmp_path):
    panel, _ = random_panel
    folds = tuning_folds(panel.dates, cfg)
    base = cfg.models.lstm
    settings = {
        CURRENT: ("k0", base),
        "readout=attention": ("k1", replace(base, readout="attention")),
    }
    path, calls = tmp_path / "results.csv", []
    results = run(fake_evaluate(calls), settings, (42, 43, 44), folds, path, lambda _: None)
    assert len(calls) == len(results) == 2 * 3 * 3
    assert set(results["year"]) == {2014, 2018, 2021}

    run(fake_evaluate(calls), settings, (42, 43, 44), folds, path, lambda _: None)
    assert len(calls) == 18  # resumed: nothing repeated

    other = {CURRENT: ("k0", base), "readout=x": ("k2", replace(base, readout="attention"))}
    run(fake_evaluate(calls), other, (42, 43, 44), folds, path, lambda _: None)
    assert len(calls) == 27  # the current configuration is not trained again
    assert len(pd.read_csv(path)) == 27


def test_summary_compares_with_the_current_configuration():
    rows = [
        {"key": key, "seed": seed, "year": year, "ic": ic + (seed - 43) / 1000}
        for key, ic in (("k0", 0.02), ("k1", 0.03), ("k2", 0.0205))
        for seed in (42, 43, 44)
        for year in (2014, 2018)
    ]
    table = summary(pd.DataFrame(rows), {CURRENT: "k0", "big": "k1", "small": "k2"})
    table = table.set_index("variante")
    assert table.loc["big", "ic_media"] == pytest.approx(0.03)
    assert table.loc["big", "ic_dev_std"] == pytest.approx((2 / 3) ** 0.5 / 1000)
    assert table.loc["big", "guadagno"] == pytest.approx(0.01)
    assert table["semi"].eq(3).all()
    assert table["vince"].tolist() == [False, True, False]  # 0.0005 is within the seed noise


def test_compare_variant_script_end_to_end(cfg, random_panel, tmp_path, monkeypatch, capsys):
    """The script on fake data with a fake network, so it runs without torch."""
    panel, _ = random_panel

    class FakeRecurrent:
        def __init__(self, params, cell, device, seed, on_epoch):
            self.params, self.on_epoch = params, on_epoch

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
    script = load_script("compare_variant")
    dev = pd.DataFrame({"date": panel.dates})
    monkeypatch.setattr(script, "load_config", lambda: cfg)
    monkeypatch.setattr(script, "load_development", lambda *_: dev)
    monkeypatch.setattr(script, "build_panel", lambda _: panel)
    monkeypatch.setattr(script, "ARTIFACTS_DIR", tmp_path)
    argv = ["compare_variant.py", "--model", "lstm", "--set", "readout=attention"]
    monkeypatch.setattr(sys, "argv", argv)

    script.main()
    out = tmp_path / "variants" / "lstm"
    assert len(pd.read_csv(out / "results.csv")) == 2 * 3 * 3
    table = pd.read_csv(out / "summary_readout-attention.csv").set_index("variante")
    assert table.loc["readout=attention", "ic_media"] == pytest.approx(1.0)
    assert table.loc["readout=attention", "vince"]
    assert "validazione 2018: IC" in capsys.readouterr().out

    script.main()  # resumes: everything is already there
    assert len(pd.read_csv(out / "results.csv")) == 18

    monkeypatch.setattr(sys, "argv", [*argv[:-1], "readout=last"])
    with pytest.raises(SystemExit, match="coincide"):
        script.main()
    monkeypatch.setattr(sys, "argv", [*argv[:-1], "readout=mean"])
    with pytest.raises(ConfigError, match="readout"):
        script.main()

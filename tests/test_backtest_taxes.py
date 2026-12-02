import pytest

from forest.backtest.taxes import LossCarryforward


def zainetto():
    return LossCarryforward(rate=0.26, carryforward_years=4)


def test_gain_is_taxed():
    assert zainetto().realize(1000.0, 2020) == pytest.approx(260.0)


def test_loss_offsets_later_gains_until_used():
    z = zainetto()
    assert z.realize(-300.0, 2020) == 0.0
    assert z.realize(200.0, 2021) == 0.0  # fully offset
    assert z.realize(500.0, 2021) == pytest.approx(0.26 * 400)  # 100 left, then taxed
    assert z.available(2021) == 0.0


def test_loss_expires_after_the_fourth_following_year():
    z = zainetto()
    z.realize(-1000.0, 2015)
    assert z.available(2019) == 1000.0
    assert z.available(2020) == 0.0
    assert z.realize(1000.0, 2020) == pytest.approx(260.0)


def test_oldest_losses_are_used_first():
    z = zainetto()
    z.realize(-100.0, 2015)
    z.realize(-100.0, 2018)
    z.realize(150.0, 2019)
    # the 2015 loss is gone, 50 of the 2018 loss remain and survive until 2022
    assert z.available(2020) == pytest.approx(50.0)
    assert z.available(2023) == 0.0


def test_tax_if_realized_does_not_change_the_state():
    z = zainetto()
    z.realize(-100.0, 2020)
    assert z.tax_if_realized(300.0, 2021) == pytest.approx(52.0)
    assert z.available(2021) == 100.0
    assert z.tax_if_realized(-50.0, 2021) == 0.0

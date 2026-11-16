from optagent.backtest.rules import size_position


def test_size_position(settings):
    assert size_position(100000, 100.0, 65, settings.risk) == 1     # risk 2000 / (25*65=1625)
    assert size_position(300000, 100.0, 65, settings.risk) == 3     # 6000 / 1625


def test_size_below_one_lot_is_zero(settings):
    assert size_position(100000, 400.0, 30, settings.risk) == 0     # BANKNIFTY: 100*30=3000 > 2000

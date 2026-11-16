from optagent.power import ES_CONTINUOUS, ES_SYSTEM_REQUIRED, keep_awake


def test_keep_awake_sets_and_resets():
    calls: list[int] = []
    with keep_awake(setter=calls.append):
        assert calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED]
    assert calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED, ES_CONTINUOUS]


def test_keep_awake_resets_on_error():
    calls: list[int] = []
    try:
        with keep_awake(setter=calls.append):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert calls[-1] == ES_CONTINUOUS

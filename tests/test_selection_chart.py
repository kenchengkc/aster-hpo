import json

from scripts.render_selection import CHART, build_chart


def test_web_chart_matches_every_archived_regret_and_threshold():
    data = build_chart()
    assert data == json.loads(CHART.read_text())
    assert data["n"] == 1000
    assert len(data["cases"]) == 10
    near_ties = data["cases"]["near_ties"]
    assert near_ties["paired"]["misses"][5] == 530
    assert near_ties["uniform"]["misses"][5] == 628
    # Passing an already rounded mean to the browser changes the fifth decimal.
    assert data["cases"]["heavy_tail_independent"]["mean"]["mean"] == 0.036925226457139575
    for case in data["cases"].values():
        for method in case.values():
            misses = method["misses"]
            assert len(misses) == 41
            assert misses == sorted(misses, reverse=True)

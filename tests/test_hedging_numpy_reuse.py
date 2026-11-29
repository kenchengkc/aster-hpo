import math

import pytest

np = pytest.importorskip("numpy")


@pytest.mark.parametrize("steps, width, cost, penalty", [(1, 1, 0, 0), (7, 5, 0.01, 0.002)])
def test_workspace_matches_reference_across_epochs(steps, width, cost, penalty):
    from benchmarks.hedging import Market, call_price, initialize, loss_and_gradient, simulate_paths
    from benchmarks.hedging_numpy_reuse import TrainingWorkspace

    market = Market(steps=steps, transaction_cost=cost, maturity=0.3, strike=1.02)
    workspace = TrainingWorkspace(9, steps, width)
    rng = np.random.default_rng(123)
    for bias in (0, 1000, -80, -1000):
        parameters = initialize(width, rng)
        parameters["b2"][0] = bias
        paths = simulate_paths(market, 9, rng)
        expected_loss, expected = loss_and_gradient(
            parameters, paths, market, regularization=penalty
        )
        with np.errstate(over="raise"):
            loss, actual = workspace.loss_and_gradient(
                parameters,
                paths,
                strike=market.strike,
                normalization=market.volatility * math.sqrt(market.maturity),
                capital=call_price(market),
                cost_rate=cost,
                regularization=penalty,
            )
        assert loss == pytest.approx(expected_loss, rel=1e-13, abs=1e-18)
        assert actual.keys() == expected.keys()
        for name in expected:
            np.testing.assert_allclose(actual[name], expected[name], rtol=1e-12, atol=1e-16)


def test_workspace_rejects_broadcastable_input_shapes():
    from benchmarks.hedging import initialize
    from benchmarks.hedging_numpy_reuse import TrainingWorkspace

    workspace = TrainingWorkspace(5, 3, 2)
    params = initialize(2, np.random.default_rng(42))
    kwargs = dict(strike=1, normalization=0.2, capital=0.1, cost_rate=0, regularization=0)
    with pytest.raises(ValueError, match="paths"):
        workspace.loss_and_gradient(params, np.ones((1, 4)), **kwargs)
    params["b1"] = np.zeros(1)
    with pytest.raises(ValueError, match="b1"):
        workspace.loss_and_gradient(params, np.ones((5, 4)), **kwargs)

import hashlib
from pathlib import Path

import numpy as np
import pytest

from benchmarks.hedging import Market, call_price, initialize, loss_and_gradient


def test_installed_companion_identifies_its_native_sources():
    from aster_hpo_native import build_info

    native_root = Path(__file__).resolve().parents[1]
    info = build_info()
    hashes = [
        hashlib.sha256((native_root / name).read_bytes()).hexdigest()
        for name in info["source_files"].split(",")
    ]
    assert info["source_sha256"] == hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()


@pytest.mark.parametrize("paths,steps,width", [(1, 1, 1), (32, 5, 3), (35, 12, 16), (257, 3, 8)])
def test_native_loss_gradients_and_output_lifetime(paths, steps, width):
    from aster_hpo_native import TrainingWorkspace

    rng = np.random.default_rng(24)
    market = Market(steps=steps, transaction_cost=0.013)
    kwargs = dict(
        strike=market.strike,
        normalization=market.volatility * np.sqrt(market.maturity),
        capital=call_price(market),
        cost_rate=market.transaction_cost,
        regularization=0.001,
    )
    prices = np.exp(rng.normal(0, 0.2, (paths, steps + 1)))
    prices.flags.writeable = False
    params = initialize(width, rng)
    workspace = TrainingWorkspace(paths, steps, width)
    loss, grads = workspace.loss_and_gradient(params, prices, **kwargs)
    expected_loss, expected_grad = loss_and_gradient(params, prices, market, regularization=0.001)
    assert loss == pytest.approx(expected_loss, rel=1e-12, abs=1e-13)
    _, second = workspace.loss_and_gradient(params, prices * 1.03, **kwargs)
    del workspace
    for name in grads:
        assert grads[name].shape == params[name].shape
        assert not np.shares_memory(grads[name], second[name])
        np.testing.assert_allclose(grads[name], expected_grad[name], rtol=1e-12, atol=1e-13)


def test_native_gradient_matches_finite_differences():
    from aster_hpo_native import TrainingWorkspace

    rng = np.random.default_rng(65)
    prices = np.exp(rng.normal(0, 0.2, (5, 4)))
    weights = initialize(3, rng)
    workspace = TrainingWorkspace(5, 3, 3)
    settings = dict(
        strike=1.1, normalization=0.18, capital=0.1, cost_rate=0.007, regularization=0.01
    )
    _, gradient = workspace.loss_and_gradient(weights, prices, **settings)
    step = 1e-6
    for name, parameter in weights.items():
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + step
            high, _ = workspace.loss_and_gradient(weights, prices, **settings)
            parameter[index] = original - step
            low, _ = workspace.loss_and_gradient(weights, prices, **settings)
            parameter[index] = original
            assert gradient[name][index] == pytest.approx((high - low) / (2 * step), abs=1e-9)


def test_native_rejects_incompatible_arrays_and_overflow():
    from aster_hpo_native import TrainingWorkspace

    workspace = TrainingWorkspace(2, 2, 3)
    params = initialize(3, np.random.default_rng(0))
    prices = np.ones((2, 3))
    settings = dict(strike=1, normalization=0.2, capital=0.08, cost_rate=0.01, regularization=0)
    for malformed in (prices.T, prices[:, ::-1], prices.astype(np.float32), prices * np.nan):
        with pytest.raises((TypeError, ValueError)):
            workspace.loss_and_gradient(params, malformed, **settings)
    with pytest.raises(ValueError):
        workspace.loss_and_gradient(dict(params, w1=np.ones((3, 2))), prices, **settings)
    with pytest.raises(ValueError):
        workspace.loss_and_gradient(dict(params, b2=np.ones(2)), prices, **settings)
    with pytest.raises(OverflowError):
        workspace.loss_and_gradient(params, prices, **dict(settings, capital=1e300))
    with pytest.raises(ValueError):
        TrainingWorkspace(2, 0, 3)

import numpy as np
import torch

from rl.learn import Config, reward_to_go, train
from rl.policy import make_net, open_side_rule


def test_returns_add_up_and_stop_at_a_crash():
    r = np.array([[1.0], [0.0], [-5.0], [1.0]])
    crashed = np.array([[False], [False], [True], [False]])
    g, _ = reward_to_go(r, crashed, 0.5, tail=1)
    assert np.allclose(g[:, 0], [1 + 0 - 1.25, -2.5, -5, 1])


def test_cut_off_returns_are_not_used():
    r = np.zeros((6, 2))
    crashed = np.zeros((6, 2), bool)
    crashed[4, 1] = True
    _, usable = reward_to_go(r, crashed, 0.9, tail=2)
    assert list(usable[:, 0]) == [True] * 4 + [False] * 2      # no crash: last two are cut off
    assert list(usable[:, 1]) == [True] * 5 + [False]          # crash at 4: known up to there


def test_net_gives_probabilities():
    torch.manual_seed(0)
    p = make_net()(torch.tensor([[29.5, 13.0, 5.4]]))
    assert p.shape == (1, 3)
    assert abs(p.sum().item() - 1) < 1e-6


def test_rule_steers_to_the_open_side():
    d = np.array([[20.0, 9.0, 4.0], [4.0, 9.0, 20.0], [6.0, 30.0, 6.0]])
    assert list(open_side_rule(d, 1.0)) == [0, 2, 1]


def test_training_is_repeatable_and_helps():
    cfg = Config(updates=25)
    net, log = train([4], seed=1, cfg=cfg)
    net2, _ = train([4], seed=1, cfg=cfg)
    for a, b in zip(net.parameters(), net2.parameters()):
        assert torch.equal(a, b)
    first, last = log[0], log[-1]
    assert last["meters_per_crash"] > 1.5 * first["meters_per_crash"]
    assert last["decisions"] == cfg.updates * cfg.steps * cfg.cars

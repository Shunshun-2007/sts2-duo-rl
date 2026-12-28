"""Reference algebra for one accepted team event at a time. Standard library only.
Samples are scalars for tests, not an autodiff learner. See references/training.md.
"""
import math


def require(cond, why):
    if not cond:
        raise ValueError(why)


def team_gae(rewards, values, kinds, *, bootstrap=None, gamma=1., battle=.97,
             macro=.995, macro_chain=False):
    """One contiguous team fragment. bootstrap=None means an actual terminal.
    Caller discards invalid fragments. kinds: 'combat' (incl. its prompts), 'macro'.
    Optional macro_chain implements folded macro rewards at gamma=1 on whole games.
    """
    n = len(rewards)
    require(n == len(values) == len(kinds) and n > 0, "length mismatch")
    require(set(kinds) <= {"combat", "macro"}, "unknown credit kind")
    require(all(0 <= x <= 1 for x in (gamma, battle, macro)), "bad decay")
    require(all(map(math.isfinite, (*rewards, *values, 0 if bootstrap is None else bootstrap))),
            "nonfinite trajectory")
    if macro_chain:
        require(bootstrap is None and gamma == 1.,
                "folded macro reference needs a complete undiscounted episode")
    adv = [0.] * n
    next_value = 0. if bootstrap is None else bootstrap
    trace = 0.
    for i in reversed(range(n)):
        delta = rewards[i] + gamma * next_value - values[i]
        lam = battle if kinds[i] == "combat" or macro_chain else macro
        trace = delta + gamma * lam * trace
        adv[i], next_value = trace, values[i]
    if macro_chain:
        acc = next_macro_v = next_macro_a = 0.
        for i in reversed(range(n)):
            acc += rewards[i]
            if kinds[i] == "macro":
                adv[i] = acc + next_macro_v - values[i] + macro * next_macro_a
                next_macro_a, next_macro_v, acc = adv[i], values[i], 0.
    return adv, [a + v for a, v in zip(adv, values)]


def relative_team_credit(wins):
    """One outcome per complete paired-seat trajectory. No within-group z score."""
    n = len(wins)
    require(n >= 2 and all(x in (0, 1) for x in wins), "need at least two binary team results")
    total = sum(wins)
    return [y - (total - y) / (n - 1) for y in wins]


def clipped_objective(log_new, log_ref, log_behavior, advantage, *, lower=.2,
                      upper=.2, is_cap=2., dual=None):
    """Surrogate to MAXIMISE. The reference and behavior logprobs are frozen."""
    require(all(math.isfinite(x) and x <= 0 for x in (log_new, log_ref, log_behavior)),
            "probabilities must be finite and positive on chosen action")
    require(math.isfinite(advantage) and 0 <= lower < 1 and 0 <= upper < math.inf
            and 0 < is_cap < math.inf, "bad coefficients")
    r = math.exp(max(-10., min(10., log_new - log_ref)))
    w = math.exp(min(log_ref - log_behavior, math.log(is_cap)))
    objective = min(r * advantage, max(1. - lower, min(1. + upper, r)) * advantage)
    if dual is not None:
        require(1. < dual < math.inf, "dual clip must exceed one")
        if advantage < 0:
            objective = max(objective, dual * advantage)
    return w * objective


def gaussian_bins(y, lo, hi, count=101, sigma_width=.75):
    """Truncated, normalized Gaussian masses on equally wide intervals."""
    require(all(map(math.isfinite, (y, lo, hi, sigma_width))) and lo < hi
            and isinstance(count, int) and count > 1 and sigma_width > 0, "bad support")
    width = (hi - lo) / count
    sigma = sigma_width * width
    center = min(hi, max(lo, y))
    cdf = [.5 * (1 + math.erf((lo + i * width - center) / (math.sqrt(2.) * sigma)))
           for i in range(count + 1)]
    prob = [b - a for a, b in zip(cdf, cdf[1:])]
    return [p / sum(prob) for p in prob]


def unit_tests():
    # Seat 0 acts, seat 1 answers a prompt, 0 acts again. The team wins once.
    a, r = team_gae([0, 0, 1], [.3, .4, .7], ["macro", "combat", "combat"], battle=1., macro=1.)
    assert all(math.isclose(x, 1) for x in r) and math.isclose(a[0], .7)
    # Fragment cutoff must not be treated as a loss.
    assert team_gae([0], [.1], ["combat"], bootstrap=.8)[1] == [.8]
    assert team_gae([0], [.1], ["combat"])[1] == [0.]
    # Constant mixed traces: macro credits travel over the intervening fight.
    _, r = team_gae([0, .2, .8], [0., 0., 0.], ["macro", "combat", "macro"],
                    battle=0., macro=1., macro_chain=True)
    assert r == [1., .2, .8]
    assert relative_team_credit([0, 0, 0]) == [0., 0., 0.]
    assert relative_team_credit([1, 1, 1]) == [0., 0., 0.]
    c = relative_team_credit([1, 0, 0, 0])
    assert c == [1., -1/3, -1/3, -1/3] and abs(sum(c)) < 1e-10
    # r=1.5, w=.5 -> clip positive at 1.2, leave negative at 1.5.
    logs = tuple(math.log(x) for x in (.3, .2, .4))
    assert math.isclose(clipped_objective(*logs, 1.), .6)
    assert math.isclose(clipped_objective(*logs, -1.), -.75)
    assert math.isclose(clipped_objective(*logs, 1., upper=.3), .65)
    assert math.isclose(clipped_objective(math.log(.9), math.log(.1), math.log(.1), -1., dual=3), -3.)
    for y in (-3., 0., .5, 1., 100.):
        p = gaussian_bins(y, 0., 1.)
        assert min(p) >= 0 and math.isclose(sum(p), 1.)
        if y == .5:
            assert p.index(max(p)) == 50
    for bad in (lambda: relative_team_credit([1]),
                lambda: team_gae([0], [.2], ["macro"], bootstrap=.5, macro_chain=True),
                lambda: clipped_objective(0., 0., -math.inf, .2)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected validation failure")
    print("PASS: team-event GAE, bootstrapping, macro folding, RLOO, asymmetric clip, HL-Gauss")


if __name__ == "__main__":
    unit_tests()

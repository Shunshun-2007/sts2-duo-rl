"""No updates. Test a local masked policy gradient on first-fight decision traces.

Diagnostic target: the host driver recorded a first combat victory on the
corresponding floor. Never count this as a run win.
"""
import numpy as np

from duo_math import team_gae, clipped_objective, require


def logprob(z, chosen):
    z = z - z.max()
    return float(z[chosen] - np.log(np.exp(z).sum()))


class GradientCheck:
    def __init__(self):
        self.teams = 0
        self.ready = 0
        self.goals = 0
        self.true_wins = 0
        self.events = [0, 0]
        self.trainable = [0, 0]
        self.seat_gradient = np.zeros((2, 24), dtype=np.float64)
        self.grad = np.zeros(24, dtype=np.float64)
        self.h = 1.e-5
        self.directions = np.random.default_rng(237).normal(size=(3, 24))
        self.directions /= np.linalg.norm(self.directions, axis=1)[:, None]
        self.fd = np.zeros(3, dtype=np.float64)

    def accept(self, policy, events, won_first, actual_win):
        """Only call on a valid episode termination. events is a first-fight prefix."""
        self.teams += 1
        self.true_wins += int(actual_win)
        if not events:
            require(not won_first, "win without a first-fight prefix")
            return
        self.ready += 1
        self.goals += int(won_first)
        n = len(events)
        adv, _ = team_gae([0.]*(n-1) + [float(won_first)], [0.]*n, ["combat"]*n)
        ws, wa, out = policy.params
        for (seat, view, chosen), a in zip(events, adv):
            self.events[seat] += 1
            z = policy.logits(view)
            if len(z) <= 1:
                continue
            self.trainable[seat] += 1
            if a == 0.:
                continue
            # Recompute the same frozen hidden activations from the seat-local inputs.
            hidden = np.tanh(np.asarray(view.state) @ ws + np.asarray(view.candidates) @ wa)
            require(np.allclose(hidden @ out, z, atol=1.e-12, rtol=0.), "logit mismatch")
            p = np.exp(z - z.max())
            p /= p.sum()
            d = a * (hidden[chosen] - p @ hidden)
            # At reference == behavior == old policy, the local PPO derivative is A grad log pi.
            self.grad += d
            self.seat_gradient[seat] += d
            log_ref = logprob(z, chosen)
            for i, u in enumerate(self.directions):
                def surrogate(delta):
                    ll = logprob(hidden @ (out + delta * u), chosen)
                    return clipped_objective(ll, log_ref, log_ref, a)
                self.fd[i] += (surrogate(self.h) - surrogate(-self.h)) / (2 * self.h)

    def result(self):
        denom = max(sum(self.trainable), 1)
        gap = np.abs((self.directions @ self.grad - self.fd) / denom)
        require(np.allclose(self.seat_gradient.sum(0), self.grad, atol=1.e-9), "double counted seats")
        require(np.max(gap) < 1.e-8, "finite difference mismatch")
        return dict(scope="first_combat_prefix_only", diagnostic_only=True, updates=0,
                    true_team_wins=self.true_wins, teams=self.teams, reached_combat=self.ready,
                    first_combat_wins=self.goals, first_combat_events=self.events,
                    events_with_choice=self.trainable, seat_contribution_norms=[
                        float(np.linalg.norm(x)/denom) for x in self.seat_gradient],
                    shared_gradient_norm=float(np.linalg.norm(self.grad)/denom),
                    objective="local PPO surrogate at behavior=ref, zero critic, lambda=.97, no entropy",
                    directions=len(self.directions), epsilon=self.h,
                    max_directional_difference=float(np.max(gap)),
                    nonzero=bool(np.linalg.norm(self.grad) > 1.e-10))

"""Finite candidate trust regions. These functions do not call a simulator."""

import numpy as np


def bracket_zero(f, lo, hi, xtol=2e-13):
    ylo, yhi = f(lo), f(hi)
    if ylo == 0:
        return lo
    if yhi == 0:
        return hi
    if ylo * yhi > 0:
        raise ValueError("unbracketed scalar optimum")
    for _ in range(100):
        mid = (lo + hi) / 2
        y = f(mid)
        if y == 0 or hi - lo < xtol:
            return mid
        if np.signbit(y) == np.signbit(ylo):
            lo, ylo = mid, y
        else:
            hi = mid
    raise ArithmeticError("bisection did not converge")


def gibbs(score, temperature):
    log_weight = -(score - np.min(score)) / temperature
    weight = np.exp(log_weight)
    return weight / weight.sum()


def kl_uniform(weight):
    positive = weight > 0
    return float(weight[positive] @ np.log(len(weight) * weight[positive]))


def ess(weight):
    return float(1.0 / (weight @ weight))


def temperature(score, target, *, shannon):
    spread = np.ptp(score)
    if spread == 0:
        return 1.0
    s = (score - np.min(score)) / spread
    lo, hi = -32.0, 32.0
    log_relative = float(np.log(max(1e-8, np.std(s) / 3)))
    for _ in range(80):
        z = s / np.exp(log_relative)
        expz = np.exp(-z)
        w = expz / expz.sum()
        mean = w @ z
        if shannon:
            error = target - kl_uniform(w)
            derivative = w @ ((z - mean) ** 2)
        else:
            n = ess(w)
            error = n - target
            derivative = 2 * n * (mean - n * ((w * w) @ z))
        if abs(error) < 2e-13:
            return float(spread * np.exp(log_relative))
        if error > 0:
            hi = log_relative
        else:
            lo = log_relative
        proposal = log_relative - error / derivative if derivative > 1e-15 else np.inf
        log_relative = proposal if lo < proposal < hi else (lo + hi) / 2
    return float(spread * np.exp(log_relative))


def squared_weight_optimum(score, n_eff):
    # Normalize for a scale-independent water-level solve.
    s = (score - score.min()) / np.ptp(score)

    def weights(height):
        w = np.maximum(height - s, 0)
        return w / w.sum()

    level = bracket_zero(lambda h: ess(weights(h)) - n_eff, 1e-15, 4.0, xtol=1e-14)
    return weights(level)


class FixedKL:
    def __init__(self, j, d, *, kappa=None):
        self.j, self.d = j, d
        self.js, self.ds = np.std(j), np.std(d)
        self.x = (j - np.mean(j)) / self.js
        self.y = (d - np.mean(d)) / self.ds
        if kappa is None:
            self.lam_free = temperature(j, len(j) / 64, shannon=False)
        else:
            self.lam_free = temperature(j, kappa, shannon=True)
        self.free = gibbs(j, self.lam_free)
        self.kappa = kl_uniform(self.free) if kappa is None else kappa
        self.lam_min_d = temperature(d, self.kappa, shannon=True)
        self.d_free = float(self.free @ d)
        self.d_min = float(gibbs(d, self.lam_min_d) @ d)

    def limit(self, fraction):
        return self.d_free + fraction * (self.d_min - self.d_free)

    def tilted(self, eta):
        s = self.j + eta * self.d
        lam = temperature(s, self.kappa, shannon=True)
        return gibbs(s, lam), lam

    def solve(self, epsilon):
        if epsilon >= self.d_free:
            return self.free, self.lam_free, 0.0
        if epsilon <= self.d_min:
            raise ValueError("outside the open efficient frontier")
        y_target = (epsilon - np.mean(self.d)) / self.ds

        def equations(ab):
            a, b = ab
            score = a * self.x + b * self.y
            w = gibbs(score, 1.0)
            mx, my = w @ self.x, w @ self.y
            x, y = self.x - mx, self.y - my
            cross = w @ (x * y)
            vy = w @ (y * y)
            jac = [[a * (w @ (x * x)) + b * cross, a * cross + b * vy], [-cross, -vy]]
            return np.array([kl_uniform(w) - self.kappa, my - y_target]), np.array(jac)

        fraction = (self.d_free - epsilon) / (self.d_free - self.d_min)
        guess = [(1 - fraction) * self.js / self.lam_free, fraction * self.ds / self.lam_min_d]
        ab = np.array(guess)
        for _ in range(30):
            residual, jac = equations(ab)
            size = np.max(abs(residual))
            if size < 1e-12:
                a, b = ab
                lam, eta = self.js / a, (b / a) * (self.js / self.ds)
                return gibbs(self.j + eta * self.d, lam), float(lam), float(eta)
            try:
                delta = np.linalg.solve(jac, residual)
            except np.linalg.LinAlgError:
                break
            for h in range(15):
                trial = ab - 2.0 ** (-h) * delta
                if np.min(trial) > 0 and np.max(abs(equations(trial)[0])) < size:
                    ab = trial
                    break
            else:
                break

        # Fallback uses monotonicity at fixed Shannon radius.
        def residual(mix):
            if mix == 1:
                return self.d_min - epsilon
            eta = self.js / self.ds * mix / (1 - mix)
            return self.tilted(eta)[0] @ self.d - epsilon

        mix = bracket_zero(residual, 0, 1, xtol=2e-14)
        eta = self.js / self.ds * mix / (1 - mix)
        w, lam = self.tilted(eta)
        return w, lam, float(eta)

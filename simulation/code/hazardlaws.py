"""
hazardlaws.py -- survival/hazard representation of scalar softening damage laws.

Notation (see manuscript):
  sigma = (1 - D(kappa)) E eps,   S(kappa) = 1 - D(kappa)   (damage survival)
  lambda(kappa) = -S'/S            (damage hazard rate)
  r(kappa) = kappa * lambda        (generalized failure rate, GFR)
Post-peak (cohesive) shapes are written in the normalized opening
  xi = w f_t / G_F,  sigma = f_t q(xi),  int_0^inf q dxi = 1,
so that the shape factor is simply  zeta = max |q'(xi)|.
"""
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma as Gamma, erfc

# ----------------------------------------------------------------------------
# 1. Damage-threshold distributions (statistical damage laws, pre-peak damage)
# ----------------------------------------------------------------------------
class Threshold:
    """Distribution of the threshold strain X; S = P(X > kappa)."""
    def __init__(self, name, S, f, params, support=(0.0, np.inf)):
        self.name, self._S, self._f, self.p, self.support = name, S, f, params, support
    def S(self, k):
        return self._S(np.asarray(k, float), **self.p)
    def f(self, k):
        return self._f(np.asarray(k, float), **self.p)
    def hazard(self, k):
        S = self.S(k)
        return np.where(S > 0, self.f(k) / np.maximum(S, 1e-300), np.inf)
    def gfr(self, k):
        return np.asarray(k, float) * self.hazard(k)
    def sigma(self, k, E=1.0):
        return E * np.asarray(k, float) * self.S(k)


def weibull(theta=1.0, m=4.0):
    S = lambda k, theta, m: np.exp(-(np.maximum(k, 0) / theta) ** m)
    f = lambda k, theta, m: (m / theta) * (np.maximum(k, 0) / theta) ** (m - 1) * np.exp(-(np.maximum(k, 0) / theta) ** m)
    return Threshold("Weibull", S, f, dict(theta=theta, m=m))


def loglogistic(alpha=1.0, beta=3.0):
    S = lambda k, alpha, beta: 1.0 / (1.0 + (np.maximum(k, 0) / alpha) ** beta)
    def f(k, alpha, beta):
        z = (np.maximum(k, 0) / alpha) ** beta
        return (beta / np.maximum(k, 1e-300)) * z / (1 + z) ** 2
    return Threshold("log-logistic", S, f, dict(alpha=alpha, beta=beta))


def lognormal(mu=0.0, s=0.3):
    def S(k, mu, s):
        k = np.maximum(k, 1e-300)
        return 0.5 * erfc((np.log(k) - mu) / (s * np.sqrt(2)))
    def f(k, mu, s):
        k = np.maximum(k, 1e-300)
        return np.exp(-(np.log(k) - mu) ** 2 / (2 * s * s)) / (k * s * np.sqrt(2 * np.pi))
    return Threshold("lognormal", S, f, dict(mu=mu, s=s))


def gamma_dist(a=6.0, b=1.0 / 6.0):
    from scipy.stats import gamma as G
    S = lambda k, a, b: G.sf(k, a, scale=b)
    f = lambda k, a, b: G.pdf(k, a, scale=b)
    return Threshold("gamma", S, f, dict(a=a, b=b))


def mixture(d1, d2, w):
    """Two-population mixture: S = w S1 + (1-w) S2 (not IGFR in general)."""
    S = lambda k: w * d1.S(k) + (1 - w) * d2.S(k)
    f = lambda k: w * d1.f(k) + (1 - w) * d2.f(k)
    return Threshold("mixture", lambda k: S(k), lambda k: f(k), {})


def moment2(d, upper=np.inf):
    """E[X^2 1{X<=upper}] by quadrature of x^2 f(x)."""
    g = lambda x: x * x * float(d.f(x))
    if np.isinf(upper):
        return quad(g, 0, np.inf, limit=400)[0]
    return quad(g, 0, upper, limit=400)[0]


def peak_by_gfr(d, kmax=50.0, n=400001):
    """Peak strain = first kappa with r(kappa) >= 1 (Proposition 2)."""
    k = np.linspace(1e-9, kmax, n)
    r = d.gfr(k)
    i = np.argmax(r >= 1.0)
    # refine by linear interpolation
    if i == 0:
        return k[0]
    return k[i - 1] + (1 - r[i - 1]) * (k[i] - k[i - 1]) / (r[i] - r[i - 1])


# ----------------------------------------------------------------------------
# 2. Post-peak softening shapes q(xi), unit area in xi = w f_t / G_F
# ----------------------------------------------------------------------------
C1, C2 = 3.0, 6.93                      # Cornelissen-Hordijk-Reinhardt (1986)
def _hord_raw(x):
    x = np.clip(x, 0, 1)
    return (1 + (C1 * x) ** 3) * np.exp(-C2 * x) - x * (1 + C1 ** 3) * np.exp(-C2)
A_HORD = quad(_hord_raw, 0, 1)[0]       # = 0.19470 (area for w/w_c in [0,1])

SHAPES = {
    "linear": dict(
        q=lambda xi: np.clip(1 - xi / 2, 0, None),
        dq=lambda xi: np.where(xi < 2, -0.5, 0.0), xmax=2.0),
    "bilinear": dict(   # Petersson (1981): kink at (0.8, 1/3), end 3.6 (units G_F/f_t)
        q=lambda xi: np.where(xi < 0.8, 1 - (2 / 3) * xi / 0.8,
                              np.clip((1 / 3) * (3.6 - xi) / 2.8, 0, None)),
        dq=lambda xi: np.where(xi < 0.8, -(2 / 3) / 0.8, np.where(xi < 3.6, -(1 / 3) / 2.8, 0.0)),
        xmax=3.6),
    "exponential": dict(
        q=lambda xi: np.exp(-xi), dq=lambda xi: -np.exp(-xi), xmax=40.0),
    "Hordijk": dict(
        q=lambda xi: _hord_raw(np.asarray(xi) * A_HORD),
        dq=lambda xi: A_HORD * _hord_dx(np.asarray(xi) * A_HORD), xmax=1 / A_HORD),
    "Hoover": dict(     # bilinear law calibrated by Hoover & Bazant (2014): s_k/f_t=0.15, G_F=70 N/m
        q=lambda xi: _hoover(np.asarray(xi, float)),
        dq=lambda xi: np.where(np.asarray(xi) < XK_H, -(1 - SK_H) / XK_H,
                               np.where(np.asarray(xi) < XF_H, -SK_H / (XF_H - XK_H), 0.0)),
        xmax=None),
    "Gaussian": dict(   # half-normal survival with unit mean
        q=lambda xi: np.exp(-np.pi * np.asarray(xi) ** 2 / 4),
        dq=lambda xi: -(np.pi * np.asarray(xi) / 2) * np.exp(-np.pi * np.asarray(xi) ** 2 / 4),
        xmax=8.0),
}

# Hoover & Bazant (2014): f_t = 3.92 MPa, G_F = 70 N/m, w_k = 0.021505 mm, sigma_k/f_t = 0.15
SK_H = 0.15
XK_H = 0.021505 * 3.92 / 0.070                    # kink opening in units of G_F/f_t
XF_H = XK_H + 2 * (1 - 0.5 * (1 + SK_H) * XK_H) / SK_H   # end point giving unit area exactly


def _hoover(xi):
    return np.where(xi < XK_H, 1 - (1 - SK_H) * xi / XK_H, np.clip(SK_H * (XF_H - xi) / (XF_H - XK_H), 0, None))


SHAPES["Hoover"]["xmax"] = XF_H


def _hord_dx(x):
    x = np.clip(x, 0, 1)
    e = np.exp(-C2 * x)
    d = 3 * C1 ** 3 * x ** 2 * e - C2 * (1 + (C1 * x) ** 3) * e - (1 + C1 ** 3) * np.exp(-C2)
    return np.where(x < 1, d, 0.0)


def shape_area(name):
    s = SHAPES[name]
    pts = {"bilinear": [0.8], "Hoover": [XK_H]}.get(name)
    return quad(lambda x: float(s["q"](x)), 0, s["xmax"], limit=400, points=pts)[0]


def shape_zeta(name, n=400001):
    """zeta = (area) * max|q'| / q(0)^2 ; with unit area and q(0)=1 it is max|q'|."""
    s = SHAPES[name]
    xi = np.linspace(0, s["xmax"], n)
    return float(np.max(np.abs(s["dq"](xi)))) * shape_area(name)


def zeta_intrinsic(kappa, sigma, kp=None):
    """Intrinsic shape factor of any tabulated post-peak branch:
    zeta = g_post * max|dsigma/dkappa| / sigma_p^2  (invariant under stretching)."""
    kappa, sigma = np.asarray(kappa), np.asarray(sigma)
    ip = np.argmax(sigma) if kp is None else np.searchsorted(kappa, kp)
    k, s = kappa[ip:], sigma[ip:]
    gpost = np.trapezoid(s, k)
    slope = np.max(np.abs(np.diff(s) / np.diff(k)))
    return gpost * slope / s[0] ** 2


# ----------------------------------------------------------------------------
# 3. Crack-band laws: variant A (stretch total strain) and B (stretch inelastic)
# ----------------------------------------------------------------------------
class CrackBandLaw:
    """Linear-elastic pre-peak + post-peak shape q, regularized for band width h.
    variant 'A': sigma = f_t q((kappa-kappa0)/sA)      (total-strain stretching)
    variant 'B': kappa = sigma/E + w/h, sigma = f_t q(w f_t/G_F)  (cohesive-consistent)
    Returns damage D(kappa) and dD/dkappa through a monotone lookup table."""
    def __init__(self, shape, E, ft, GF, h, variant="B", n=20001):
        self.shape, self.E, self.ft, self.GF, self.h, self.variant = shape, E, ft, GF, h, variant
        s = SHAPES[shape]
        self.k0 = ft / E
        lch = E * GF / ft ** 2
        self.lch = lch
        self.zeta = shape_zeta(shape)
        xi = np.concatenate([s["xmax"] * np.linspace(0, 1, n) ** 2, [s["xmax"] * 50]])   # refined near the peak
        q = np.asarray(s["q"](xi), float)
        if variant == "A":
            gpre = ft ** 2 / (2 * E)
            if GF / h <= gpre:
                raise ValueError("h exceeds h_max = 2 l_ch for variant A")
            # g_post = ft * sA * (G_F/ft) * area(=1)  -> in xi units: kappa-k0 = sA_xi * xi
            sxi = (GF / h - gpre) / ft         # strain per unit xi: g_post = ft*sxi*area(=1)
            kap = self.k0 + sxi * xi
        else:
            if h * self.zeta >= lch:
                raise ValueError("h exceeds h_max = l_ch/zeta for variant B")
            w = xi * GF / ft
            kap = ft * q / E + w / h
        sig = ft * q
        self.kap_tab = np.concatenate([[0.0], kap])
        self.sig_tab = np.concatenate([[0.0], sig])
        assert np.all(np.diff(self.kap_tab) > 0), "non-monotone table (snap-back at element level)"

    def stress(self, kappa):
        return np.interp(kappa, self.kap_tab, self.sig_tab, right=0.0)

    def damage(self, kappa):
        kappa = np.asarray(kappa, float)
        sig = self.stress(kappa)
        D = np.where(kappa > self.k0, 1 - sig / (self.E * np.maximum(kappa, 1e-300)), 0.0)
        return np.clip(D, 0.0, 1.0 - 1e-6)    # tiny residual stiffness keeps K regular

    def ddamage(self, kappa):
        """dD/dkappa = (sigma - kappa dsigma/dkappa)/(E kappa^2) for kappa>k0."""
        kappa = np.asarray(kappa, float)
        i = np.clip(np.searchsorted(self.kap_tab, kappa) - 1, 0, len(self.kap_tab) - 2)
        ds = (self.sig_tab[i + 1] - self.sig_tab[i]) / (self.kap_tab[i + 1] - self.kap_tab[i])
        ds = np.where(kappa > self.kap_tab[-1], 0.0, ds)
        sig = self.stress(kappa)
        out = (sig - kappa * ds) / (self.E * np.maximum(kappa, 1e-300) ** 2)
        return np.where(kappa > self.k0, out, 0.0)


def Lc_formula(zeta, lch, h, variant, Sp=1.0, gpre_ratio=0.5):
    """Critical bar length (Theorem 1). gpre_ratio = E g_pre / sigma_p^2 (=1/2 if linear pre-peak)."""
    if variant == "A":
        return h + Sp * (lch - h * gpre_ratio) / zeta
    return lch / zeta

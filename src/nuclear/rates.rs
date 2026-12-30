//! Reaction rates N_A<σv> [cm³ mol^-1 s^-1]: the analytic fits of Caughlan & Fowler
//! (1988, CF88), and REACLIB fits for the rates MESA's `basic.net` takes from JINA
//! REACLIB (coefficients from MESA's `jina_reaclib_results_20171020_default`).

use crate::ad::Real;

pub struct T9<S> {
    t9: S,
    t913: S,
    t923: S,
    t943: S,
    t953: S,
    t9m13: S,
    t9m23: S,
    t9m32: S,
    t9m1: S,
    t9m12: S,
    ln_t9: S,
}

impl<S: Real> T9<S> {
    pub fn new(t: S) -> Self {
        let t9 = t * 1.0e-9;
        let t913 = t9.cbrt();
        let t923 = t913 * t913;
        Self {
            t9,
            t913,
            t923,
            t943: t9 * t913,
            t953: t9 * t923,
            t9m13: t913.recip(),
            t9m23: t923.recip(),
            t9m32: t9.powf(-1.5),
            t9m1: t9.recip(),
            t9m12: t9.sqrt().recip(),
            ln_t9: t9.ln(),
        }
    }
}

/// Polynomial c₀ + c₁ T9^{1/3} + c₂ T9^{2/3} + c₃ T9 + c₄ T9^{4/3} + c₅ T9^{5/3}.
fn poly<S: Real>(t: &T9<S>, c: [f64; 6]) -> S {
    t.t913 * c[1] + t.t923 * c[2] + t.t9 * c[3] + t.t943 * c[4] + t.t953 * c[5] + c[0]
}

/// p(p, e⁺ν)d
pub fn pp<S: Real>(t: &T9<S>) -> S {
    t.t9m23 * (t.t9m13 * -3.380).exp() * poly(t, [1.0, 0.123, 1.09, 0.938, 0.0, 0.0]) * 4.01e-15
}

/// p(e⁻p, ν)d, CF88. Multiply by ρY_e (cm⁶ mol⁻² s⁻¹ → cm³ mol⁻¹ s⁻¹).
pub fn pep<S: Real>(t: &T9<S>) -> S {
    t.t9m23 * t.t9m12 * (t.t9m13 * -3.380).exp() * (t.t913 * -0.729 + t.t923 * 9.82 + 1.0) * 1.36e-20
}

/// ⁷Be(e⁻, ν)⁷Li, CF88. Multiply by ρY_e for the capture rate per ⁷Be [s⁻¹].
pub fn be7_ec<S: Real>(t: &T9<S>) -> S {
    let a = t.t9m1 * (t.t9m1 * 2.515e-3).exp() * 0.0027;
    t.t9m12 * (t.t913 * -0.537 + t.t923 * 3.86 + a + 1.0) * 1.34e-10
}

/// Σ exp(a₀ + a₁/T9 + a₂ T9^{-1/3} + a₃ T9^{1/3} + a₄ T9 + a₅ T9^{5/3} + a₆ ln T9).
fn reaclib<S: Real>(t: &T9<S>, sets: &[[f64; 7]]) -> S {
    let mut sum = S::from(0.0);
    for a in sets {
        sum += (t.t9m1 * a[1] + t.t9m13 * a[2] + t.t913 * a[3] + t.t9 * a[4] + t.t953 * a[5] + t.ln_t9 * a[6] + a[0]).exp();
    }
    sum
}

/// ⁷Be(p, γ)⁸B (REACLIB nacr).
pub fn be7_p<S: Real>(t: &T9<S>) -> S {
    reaclib(t, &[
        [7.733990, -7.345000, 0.0, 0.0, 0.0, 0.0, -1.5],
        [12.53150, 0.0, -10.26400, -0.2034720, 0.1210830, -7.000630e-3, -0.666667],
    ])
}

/// ¹⁵N(p, γ)¹⁶O (REACLIB li10).
pub fn n15_pg<S: Real>(t: &T9<S>) -> S {
    reaclib(t, &[
        [14.54440, -10.22950, 0.0, 0.0, 0.0459037, 0.0, -1.5],
        [6.590560, -2.923150, 0.0, 0.0, 0.0, 0.0, -1.5],
        [20.01760, 0.0, -15.24000, 0.334926, 4.590880, -4.784680, -0.666667],
    ])
}

/// ¹⁵N(p, α)¹²C (REACLIB nacr).
pub fn n15_pa<S: Real>(t: &T9<S>) -> S {
    reaclib(t, &[
        [27.47640, 0.0, -15.25300, 1.593180, 2.447900, -2.197080, -0.666667],
        [-6.575220, -1.163800, 0.0, 22.71050, -2.907070, 0.205754, -1.5],
        [20.89720, -7.406000, 0.0, 0.0, 0.0, 0.0, -1.5],
        [-4.873470, -2.021170, 0.0, 30.84970, -8.504330, -1.544260, -1.5],
    ])
}

/// ⁴He(αα, γ)¹²C, N_A²<σv> [cm⁶ mol⁻² s⁻¹] (REACLIB fy05, Fynbo et al. 2005).
pub fn triple_alpha<S: Real>(t: &T9<S>) -> S {
    reaclib(t, &[
        [-11.7884, -1.02446, -23.57, 20.4886, -12.9882, -20.0, -2.16667],
        [-0.971052, 0.0, -37.06, 29.3493, -115.507, -10.0, -1.33333],
        [-24.3505, -4.12656, -13.49, 21.4259, -1.34769, 0.0879816, -13.1653],
    ])
}

/// ¹²C(α, γ)¹⁶O (REACLIB nac2, NACRE II).
pub fn c12_ag<S: Real>(t: &T9<S>) -> S {
    reaclib(t, &[
        [254.634, -1.84097, 103.411, -420.567, 64.0874, -12.4624, 137.303],
        [69.6526, -1.39254, 58.9128, -148.273, 9.08324, -0.541041, 70.3554],
    ])
}

/// ¹⁴N(α, γ)¹⁸F (REACLIB il10).
pub fn n14_ag<S: Real>(t: &T9<S>) -> S {
    reaclib(t, &[
        [13.8995, -10.9656, -5.6227, 0.0, 0.0, 0.0, -1.5],
        [0.196838, -5.16034, 0.0, 0.0, 0.0, 0.0, -1.5],
        [21.5339, 0.0, -36.2504, 0.0, 0.0, -5.0, -0.666667],
    ])
}

/// ¹⁶O(α, γ)²⁰Ne (REACLIB co10).
pub fn o16_ag<S: Real>(t: &T9<S>) -> S {
    reaclib(t, &[
        [9.50848, -12.7643, 0.0, -3.65925, 0.714224, -0.00107508, -1.5],
        [3.88571, -10.3585, 0.0, 0.0, 0.0, 0.0, -1.5],
        [23.903, 0.0, -39.7262, -0.210799, 0.442879, -0.0797753, -0.666667],
    ])
}

/// ²⁰Ne(α, γ)²⁴Mg (REACLIB il10).
pub fn ne20_ag<S: Real>(t: &T9<S>) -> S {
    reaclib(t, &[
        [-38.7055, -2.50605, 0.0, 0.0, 0.0, 0.0, -1.5],
        [24.5058, 0.0, -46.2525, 5.58901, 7.61843, -3.683, -0.666667],
        [-8.79827, -12.7809, 0.0, 16.9229, -2.57325, 0.208997, -1.5],
        [1.98307, -9.22026, 0.0, 0.0, 0.0, 0.0, -1.5],
    ])
}

/// ³He(³He, 2p)⁴He
pub fn he3_he3<S: Real>(t: &T9<S>) -> S {
    t.t9m23 * (t.t9m13 * -12.276).exp() * poly(t, [1.0, 0.034, -0.522, -0.124, 0.353, 0.213]) * 6.04e10
}

/// ³He(⁴He, γ)⁷Be
pub fn he3_he4<S: Real>(t: &T9<S>) -> S {
    let t9a = t.t9 / (t.t9 * 0.0495 + 1.0);
    t9a.powf(5.0 / 6.0) * t.t9m32 * (t9a.cbrt().recip() * -12.826).exp() * 5.61e6
}

/// ¹²C(p, γ)¹³N
pub fn c12_p<S: Real>(t: &T9<S>) -> S {
    t.t9m23
        * (t.t9m13 * -13.690 - (t.t9 / 1.500).powi(2)).exp()
        * poly(t, [1.0, 0.030, 1.19, 0.254, 2.06, 1.12])
        * 2.04e7
        + t.t9m32 * (t.t9m1 * -4.925).exp() * 1.08e5
        + t.t9m32 * (t.t9m1 * -18.179).exp() * 2.15e5
}

/// ¹⁴N(p, γ)¹⁵O
pub fn n14_p<S: Real>(t: &T9<S>) -> S {
    t.t9m23
        * (t.t9m13 * -15.228 - (t.t9 / 3.294).powi(2)).exp()
        * poly(t, [1.0, 0.027, -0.778, -0.149, 0.261, 0.127])
        * 4.90e7
        + t.t9m32 * (t.t9m1 * -3.011).exp() * 2.37e3
        + (t.t9m1 * -12.530).exp() * 2.19e4
}

/// ¹⁶O(p, γ)¹⁷F
pub fn o16_p<S: Real>(t: &T9<S>) -> S {
    (t.t923 * (-((t.t923 * -0.728).exp()) * 2.13 + 3.13)).recip() * (t.t9m13 * -16.692).exp() * 1.50e8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad::{Ad, DualNum, grad, seed};

    /// ν = d ln ⟨σv⟩ / d ln T, by AD.
    fn nu(rate: fn(&T9<Ad>) -> Ad, t: f64) -> f64 {
        let r = rate(&T9::new(seed(t.ln(), 0).exp()));
        grad(&r)[0] / r.re
    }

    #[test]
    fn temperature_sensitivities_at_solar_core() {
        // Non-resonant rates: ν ≈ (τ − 2)/3 with τ = 3 E₀/kT (Gamow peak);
        // ≈ 3.8 for p+p, ≈ 18 for ¹²C+p and ≈ 20 for ¹⁴N+p at T₆ = 15.
        let t = 1.5e7;
        for (name, rate, lo, hi) in [
            ("pp", pp as fn(&T9<Ad>) -> Ad, 3.6, 4.2),
            ("c12_p", c12_p, 17.0, 19.0),
            ("n14_p", n14_p, 19.0, 21.0),
            ("he3_he3", he3_he3, 15.0, 17.0),
        ] {
            let v = nu(rate, t);
            assert!((lo..hi).contains(&v), "nu({name}) = {v}");
        }
    }

    #[test]
    fn helium_burning_rates() {
        // Triple-α: above T₉ ≈ 0.1 the rate is set by the ⁸Be and ¹²C(0⁺₂) resonances,
        // N_A²<σv> ≈ 2.79×10⁻⁸ T₉⁻³ exp(−4.4027/T₉) (Caughlan & Fowler 1988); the Fynbo
        // et al. (2005) rate is within ~20% of it there.
        for t9 in [0.1f64, 0.15, 0.2, 0.3] {
            let cf88 = 2.79e-8 * t9.powi(-3) * (-4.4027 / t9).exp();
            let ratio = triple_alpha(&T9::new(t9 * 1e9)) / cf88;
            assert!((0.8..1.25).contains(&ratio), "T9 = {t9}: ratio {ratio}");
        }
        // Temperature sensitivities ν = d ln λ / d ln T at 10⁸ K: ≈ 4.4027/T₉ − 3 = 41
        // for triple-α; ≈ (32.12/3) T₉^{−1/3} − 2/3 ≈ 22 for the non-resonant ¹²C(α,γ).
        let nu = |f: &dyn Fn(&T9<f64>) -> f64, t: f64| {
            let h = 1e-5;
            ((f(&T9::new(t * (1.0 + h)))).ln() - (f(&T9::new(t * (1.0 - h)))).ln()) / (2.0 * h)
        };
        let n3a = nu(&|t| triple_alpha(t), 1e8);
        let nc = nu(&|t| c12_ag(t), 1e8);
        assert!((38.0..44.0).contains(&n3a), "nu(3α) = {n3a}");
        assert!((18.0..25.0).contains(&nc), "nu(C12αγ) = {nc}");
        // ¹²C(α,γ) at T₉ = 0.2: N_A<σv> ≈ 10⁻¹⁶–10⁻¹⁵ cm³ mol⁻¹ s⁻¹ (S(300 keV) ≈ 150 keV b).
        let c = c12_ag(&T9::new(2e8));
        assert!((1e-17..1e-14).contains(&c), "C12(a,g) = {c:e}");
        // ¹⁶O(α,γ) is far slower than ¹²C(α,γ) at helium-burning temperatures.
        assert!(o16_ag(&T9::new(2e8)) < 1e-2 * c);
    }

    #[test]
    fn branchings_at_solar_core() {
        // pep/pp ≈ 2–5×10⁻³ at the solar centre (ρY_e ≈ 130); ¹⁵N(p,γ)/(p,α) ≈ 1/2000
        // (the CN cycle leaks to the ON cycle once per ~2000 turns); ⁷Be captures an
        // electron ~10³ times more often than a proton (ppIII ≈ 0.1% of ³He+⁴He).
        let t = T9::new(1.5e7f64);
        let pep_pp = pep(&t) * 130.0 / pp(&t);
        assert!((2e-3..5e-3).contains(&pep_pp), "pep/pp = {pep_pp:e}");
        let f_pg = n15_pg(&t) / n15_pa(&t);
        assert!((3e-4..8e-4).contains(&f_pg), "15N(p,g)/(p,a) = {f_pg:e}");
        let ec_pg = be7_ec(&t) * 130.0 / (be7_p(&t) * 150.0 * 0.35);
        assert!((3e2..3e3).contains(&ec_pg), "7Be ec/pg = {ec_pg:e}");
    }

    #[test]
    fn pp_rate_at_solar_core() {
        // CF88 p+p evaluated by hand at T₉ = 0.015: N_A⟨σv⟩ = 8.18×10⁻²⁰ cm³ mol⁻¹ s⁻¹.
        let r = pp(&T9::new(1.5e7f64));
        assert!((r / 8.18e-20 - 1.0).abs() < 2e-3, "pp = {r:e}");
    }
}

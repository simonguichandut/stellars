//! Plasma screening of nuclear reactions: Chugunov, DeWitt & Yakovlev (2007, PhRvD
//! 76, 025028), as implemented in MESA (its default `screening_mode = 'chugunov'`).
//!
//! The enhancement factor is exp(h), with h the mean-field potential of the fit to
//! their MKB calculations (their eq. 19), evaluated at an effective coupling
//! Γ̃ = Γ / (1 + α ζ + β ζ² + γ ζ³)^{1/3} that accounts for quantum effects through
//! ζ ∝ (T_p/T)^{2/3}, with T_p the plasma temperature of the reacting pair (eqs. 2, 3,
//! 21). It covers weak (Γ ≪ 1), intermediate and strong (Γ ≫ 1) screening with one
//! formula. In the weak limit h → √3 Γ^{3/2}, the Debye–Hückel ion screening (MESA's
//! choice: electron screening is not included). As in MESA, T is floored at 0.1 T_p
//! (blended from 0.2 T_p), Γ is capped at 600 (blended from 590), and h at 300.
//!
//! Composition enters through Σ Y_i (ions per baryon) and Y_e, and derivatives with
//! respect to both are returned for the network Jacobian.

use num_dual::DualSVec;

use crate::ad::{Real, partials};
use crate::constants::{E2, H_PLANCK, K_B, N_A};

const HBAR: f64 = H_PLANCK / (2.0 * std::f64::consts::PI);

const C_A1: f64 = 2.7822;
const C_A2: f64 = 98.34;
const C_B1: f64 = -1.7476;
const C_B2: f64 = 66.07;
const C_B3: f64 = 1.12;
const C_B4: f64 = 65.0;
const ALFA: f64 = 0.022;
const GAM_FIT_LIM: f64 = 600.0;
const GAM_BLEND: f64 = 590.0;
const TP1: f64 = 0.1;
const TP2: f64 = 0.2;
const H_MAX: f64 = 300.0;

/// Cosine blend weight from 0 at `lo` to 1 at `hi`.
fn blend<S: Real>(x: S, lo: f64, hi: f64) -> S {
    -((x - lo) * (std::f64::consts::PI / (hi - lo))).cos() * 0.5 + 0.5
}

/// h = ln(enhancement) for charges z1, z2.
fn ln_factor<S: Real>(z1: f64, z2: f64, rho: S, t: S, sum_y: S, ye: S) -> S {
    let c_a3 = 3f64.sqrt() - C_A1 / C_A2.sqrt();
    let n_ion = rho * sum_y * N_A;
    let m_av = sum_y.recip() / N_A; // mean ion mass [g]
    let n_e = rho * ye * N_A;
    let a_e = (n_e * (4.0 * std::f64::consts::PI / 3.0)).recip().cbrt();
    let a_av = a_e * (0.5 * (z1.cbrt() + z2.cbrt()));
    let z1z2 = z1 * z2;
    // Plasma frequency and temperature of the pair (their eq. 2).
    let wp = (n_ion / m_av * (4.0 * std::f64::consts::PI * z1z2 * E2)).sqrt();
    let tp = wp * (HBAR / K_B);
    let tn = t / tp;
    let tk = if tn.re() <= TP1 {
        tp * TP1
    } else if tn.re() <= TP2 {
        let a = blend(tn, TP1, TP2);
        tp * TP1 * (-a + 1.0) + tp * TP2 * a
    } else {
        t
    };
    let zeta = (tp * tp / (tk * tk) * (4.0 / (3.0 * std::f64::consts::PI.powi(2)))).cbrt();
    let mut gam = (a_av * tk).recip() * (z1z2 * E2 / K_B);
    if gam.re() >= GAM_FIT_LIM {
        gam = S::from(GAM_FIT_LIM);
    } else if gam.re() >= GAM_BLEND {
        let a = blend(gam, GAM_BLEND, GAM_FIT_LIM);
        gam = gam * (-a + 1.0) + a * GAM_FIT_LIM;
    }
    let beta = -gam.recip() * 0.6 + 0.41;
    let gama = gam.recip() * 2.2 + 0.06;
    let u = zeta * ALFA + beta * zeta * zeta + gama * zeta * zeta * zeta + 1.0;
    let gt = gam * u.powf(-1.0 / 3.0);
    let gt2 = gt * gt;
    let t1 = gt * gt.sqrt() * ((gt + C_A2).sqrt().recip() * C_A1 + (gt + 1.0).recip() * c_a3);
    let t2 = gt2 * C_B1 / (gt + C_B2);
    let t3 = gt2 * C_B3 / (gt2 + C_B4);
    let h = t1 + t2 + t3;
    if h.re() > H_MAX { S::from(H_MAX) } else { h }
}

/// Enhancement factor f for a reaction between charges `z1`, `z2` in a plasma with
/// `sum_y` = Σ Y_i ions and `ye` electrons per baryon; also d ln f/d Σ Y and
/// d ln f/d Y_e (so d ln f/d Y_j = d ln f/d Σ Y + Z_j d ln f/d Y_e).
pub fn chugunov<S: Real>(z1: f64, z2: f64, rho: S, t: S, sum_y: f64, ye: f64) -> (S, S, S) {
    type N<S> = DualSVec<S, 2>;
    let sy = N::<S>::from_re(S::from(sum_y)).derivative(0);
    let ye = N::<S>::from_re(S::from(ye)).derivative(1);
    let h = ln_factor(z1, z2, N::from_re(rho), N::from_re(t), sy, ye);
    let [d_sy, d_ye] = partials(&h);
    (h.re.exp(), d_sy, d_ye)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad::{grad, seed};
    use proptest::prelude::*;

    /// Σ Y and Y_e for mass fractions of H and He (the rest ignored).
    fn plasma(x: f64, y: f64) -> (f64, f64) {
        (x + y / 4.0, x + y / 2.0)
    }

    #[test]
    fn weak_limit_is_debye_huckel_ion_screening() {
        // Γ ≪ 1 and T ≫ T_p: h → √3 Γ^{3/2} with Γ = Z₁Z₂e²/(a k T), a from the
        // electron density as in the code: h ≈ Z₁Z₂ e³ (4π n_ion... ) — checked
        // numerically against the closed form.
        let (rho, t) = (1.0e-2, 1.0e8);
        let (sy, ye) = plasma(0.7, 0.3);
        let h = ln_factor(1.0, 1.0, rho, t, sy, ye);
        let a_e = (3.0 / (4.0 * std::f64::consts::PI * rho * ye * N_A)).cbrt();
        let gam = E2 / (a_e * K_B * t);
        let weak = 3f64.sqrt() * gam.powf(1.5);
        assert!(gam < 1e-3);
        assert!((h / weak - 1.0).abs() < 0.02, "h = {h:e}, √3 Γ^1.5 = {weak:e}");
    }

    #[test]
    fn solar_core_and_red_giant_core() {
        // Solar centre: a few per cent for p + p.
        let (sy, ye) = plasma(0.35, 0.63);
        let (f, _, _) = chugunov(1.0, 1.0, 150.0, 1.57e7, sy, ye);
        assert!(f > 1.02 && f < 1.08, "pp in the Sun: {f}");
        // Red-giant core near the tip (Γ_αα ≈ 0.5): the triple-α enhancement is a few,
        // far below the weak-screening value exp(0.188 Z₁Z₂ ζ √ρ T₆^-1.5) ≈ 26.
        let (sy, ye) = plasma(0.0, 1.0);
        let (rho, t) = (8.0e5, 7.5e7);
        let f3a = chugunov(2.0, 2.0, rho, t, sy, ye).0 * chugunov(2.0, 4.0, rho, t, sy, ye).0;
        assert!(f3a > 1.5 && f3a < 8.0, "3α screening at the RGB tip: {f3a}");
    }

    #[test]
    fn strong_limit_tracks_the_coupling() {
        // Γ ≫ 1, T ≫ T_p: h ≈ 1.0 Γ (Salpeter's strong limit 0.9 Γ, Chugunov et al.'s
        // fit ≈ 1.06 Γ − 2.2 ln-ish corrections).
        let (sy, ye) = (1.0 / 12.0, 0.5);
        for (rho, t) in [(1.0e9, 1.0e9), (1.0e10, 1.0e9)] {
            let h = ln_factor(6.0, 6.0, rho, t, sy, ye);
            let a_e = (3.0 / (4.0 * std::f64::consts::PI * rho * ye * N_A)).cbrt();
            let gam = 36.0 * E2 / (a_e * 6f64.cbrt() * K_B * t);
            assert!(gam > 3.0);
            assert!(h / gam > 0.7 && h / gam < 1.1, "ρ = {rho:e}: h = {h}, Γ = {gam}");
        }
    }

    proptest! {
        #[test]
        fn derivatives_match_finite_differences(
            lrho in -2.0f64..9.0, lt in 6.8f64..9.0, x in 0.0f64..0.7, z1 in 1u8..7, z2 in 1u8..9,
        ) {
            let (rho, t, (z1, z2)) = (10f64.powf(lrho), 10f64.powf(lt), (z1 as f64, z2 as f64));
            let (sy, ye) = plasma(x, 1.0 - x);
            let (f, d_sy, d_ye) = chugunov(z1, z2, seed(rho, 0), seed(t, 1), sy, ye);
            // Difference h = ln f itself: in the weak limit ln(f) of a rounded f = e^h
            // loses ~10⁻¹⁶ absolute, which the central difference amplifies to ~10⁻⁹.
            let lnf = |rho: f64, t: f64, sy: f64, ye: f64| ln_factor(z1, z2, rho, t, sy, ye);
            let h = 1e-6;
            let fd_sy = (lnf(rho, t, sy * (1.0 + h), ye) - lnf(rho, t, sy * (1.0 - h), ye)) / (2.0 * h * sy);
            let fd_ye = (lnf(rho, t, sy, ye * (1.0 + h)) - lnf(rho, t, sy, ye * (1.0 - h))) / (2.0 * h * ye);
            let fd_rho = (lnf(rho * (1.0 + h), t, sy, ye) - lnf(rho * (1.0 - h), t, sy, ye)) / (2.0 * h * rho);
            let fd_t = (lnf(rho, t * (1.0 + h), sy, ye) - lnf(rho, t * (1.0 - h), sy, ye)) / (2.0 * h * t);
            let g = grad(&f);
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-5 * (a.abs() + b.abs()) + 1e-9;
            prop_assert!(close(d_sy.re, fd_sy), "d/dΣY {} vs {}", d_sy.re, fd_sy);
            prop_assert!(close(d_ye.re, fd_ye), "d/dYe {} vs {}", d_ye.re, fd_ye);
            prop_assert!(close(g[0] / f.re, fd_rho), "d/dρ {} vs {}", g[0] / f.re, fd_rho);
            prop_assert!(close(g[1] / f.re, fd_t), "d/dT {} vs {}", g[1] / f.re, fd_t);
        }
    }
}

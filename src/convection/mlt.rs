//! Mixing-length theory with constant α (Böhm-Vitense 1958, in the form of
//! Cox & Giuli 1968 / Kippenhahn, Weigert & Weiss 2012 §7), Schwarzschild criterion.
//!
//! With W = ∇_rad − ∇_ad and the efficiency parameter
//!   U = 3acT³ / (c_P ρ² κ Λ²) · √(8 H_P / (g δ)),     Λ = α H_P,
//! the gradient follows from the cubic (ξ − U)³ + (8U/9)(ξ² − U² − W) = 0 with
//! ξ² = ∇ − ∇_ad + U². We solve for x = ξ − U ≥ 0 to avoid cancellation.
//!
//! Written out, with x ∝ v_conv and S = ∇ − ∇_e the superadiabatic excess of the
//! surroundings over a convective element, the cubic combines
//!   ∇_rad − ∇ = (9/8U) x S        (flux: radiative deficit carried by convection),
//!   ∇ − ∇_ad = S + 2U x           (radiative losses of the elements),
//!   S = x²                        (the velocity set by the driving, instantly).
//!
//! Time-dependent convection replaces the last relation by a relaxation of the
//! velocity towards its driven value over the turnover time,
//!   dx/dt = (S − x²)/τ,           τ = √(8 H_P/(g δ)) = Λ/v₀,  v = v₀ x,
//! integrated by backward Euler over the step, from the start-of-step velocity
//! (in the spirit of Kuhfuss 1986 and of MESA's TDC, Jermyn et al. 2023, without
//! their turbulent-energy and overshooting terms). For dt ≫ τ it is the cubic above;
//! for dt ≪ τ the velocity is frozen and the convective flux responds to the
//! structure only through S, which damps the spurious fast thermal modes that
//! instantaneous MLT has in superadiabatic ionization zones when dt is much shorter
//! than the turnover time. Convection still requires ∇_rad > ∇_ad (Schwarzschild).

use super::{ConvInput, ConvOutput, Convection, Tdc};
use crate::ad::{Ad, Real};
use crate::constants::{A_RAD, C_LIGHT};

#[derive(Debug, Clone, Copy)]
pub struct Mlt {
    pub alpha: f64,
}

/// f(x) = x³ + c (x² + 2Ux − W) with c = 8U/9.
fn cubic<S: Real>(x: S, u: S, w: S) -> S {
    x * x * x + u * (8.0 / 9.0) * (x * x + u * x * 2.0 - w)
}

/// Positive root of the MLT cubic in f64. f is convex for x ≥ 0 with f(0) < 0, so
/// Newton from an upper bound converges monotonically.
pub fn cubic_root(u: f64, w: f64) -> f64 {
    let c = 8.0 * u / 9.0;
    let mut x = w / ((u * u + w).sqrt() + u);
    for _ in 0..200 {
        let f = cubic(x, u, w);
        let fp = 3.0 * x * x + c * (2.0 * x + 2.0 * u);
        let dx = f / fp;
        x -= dx;
        if dx.abs() <= 1.0e-15 * x.abs() {
            break;
        }
    }
    x.max(0.0)
}

/// Time-dependent residual in x: backward-Euler velocity relaxation with S eliminated
/// through the flux and element relations, D = ∇ − ∇_ad = (W + 9x²/4)/(1 + 9x/(8U)):
///   g(x) = a x² + x − x_old − a (D(x) − 2U x),   a = dt/τ.
fn tdc_residual<S: Real>(x: S, u: S, w: S, a: S, x_old: S) -> S {
    let d = (w + x * x * 2.25) / (x * (9.0 / 8.0) / u + 1.0);
    a * x * x + x - x_old - a * (d - u * x * 2.0)
}

fn tdc_nabla_excess<S: Real>(x: S, u: S, w: S) -> S {
    (w + x * x * 2.25) / (x * (9.0 / 8.0) / u + 1.0)
}

/// Root x ≥ 0 of `tdc_residual` in f64. g(0) = −x_old − a W < 0 and g → +∞, and the
/// root lies below max(x_old, √W, …); bisection on a bracket, then Newton polish.
pub fn tdc_root(u: f64, w: f64, a: f64, x_old: f64) -> f64 {
    let g = |x: f64| tdc_residual(x, u, w, a, x_old);
    let (mut lo, mut hi) = (0.0f64, x_old.max(w.sqrt()).max(1e-300) * 2.0 + 1e-30);
    while g(hi) < 0.0 {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if g(mid) < 0.0 { lo = mid } else { hi = mid }
        if hi - lo <= 1e-14 * hi {
            break;
        }
    }
    0.5 * (lo + hi)
}

impl Mlt {
    fn eval<S: Real>(&self, inp: &ConvInput<S>) -> ConvOutput<S> {
        if let Some(tdc) = inp.tdc {
            return self.eval_tdc(inp, tdc);
        }
        let w = inp.nabla_rad - inp.nabla_ad;
        let zero = S::from(0.0);
        if !(w.re() > 0.0) {
            return ConvOutput { nabla: inp.nabla_rad, v_conv: zero, d_mix: zero, convective: false };
        }
        let lambda = inp.hp * self.alpha;
        let u = inp.t.powi(3) * (3.0 * A_RAD * C_LIGHT) / (inp.cp * inp.rho * inp.rho * inp.kappa * lambda * lambda)
            * (inp.hp * 8.0 / (inp.g * inp.delta)).sqrt();

        // Root in f64, then one Newton step in S arithmetic for its derivatives.
        let x0 = cubic_root(u.re(), w.re());
        let (ur, c) = (u.re(), 8.0 * u.re() / 9.0);
        let fp = 3.0 * x0 * x0 + c * (2.0 * x0 + 2.0 * ur);
        let x = S::from(x0) - cubic(S::from(x0), u, w) / fp;

        let nabla = inp.nabla_ad + x * x + u * x * 2.0;
        let v_conv = lambda * x * (inp.g * inp.delta / (inp.hp * 8.0)).sqrt();
        ConvOutput { nabla, v_conv, d_mix: v_conv * lambda / 3.0, convective: true }
    }

    fn eval_tdc<S: Real>(&self, inp: &ConvInput<S>, tdc: Tdc) -> ConvOutput<S> {
        let w = inp.nabla_rad - inp.nabla_ad;
        let zero = S::from(0.0);
        if !(w.re() > 0.0) {
            return ConvOutput { nabla: inp.nabla_rad, v_conv: zero, d_mix: zero, convective: false };
        }
        let lambda = inp.hp * self.alpha;
        let u = inp.t.powi(3) * (3.0 * A_RAD * C_LIGHT) / (inp.cp * inp.rho * inp.rho * inp.kappa * lambda * lambda)
            * (inp.hp * 8.0 / (inp.g * inp.delta)).sqrt();
        // v = v₀ x with v₀ = Λ √(g δ/(8 H_P)); τ = Λ/v₀.
        let v0 = lambda * (inp.g * inp.delta / (inp.hp * 8.0)).sqrt();
        let a = v0 * tdc.dt / lambda;
        let x_old = v0.recip() * tdc.v_old;

        let x0 = tdc_root(u.re(), w.re(), a.re(), x_old.re());
        // One Newton step in S arithmetic for the derivatives (x0 is the f64 root).
        let h = 1e-7 * x0.max(1e-30);
        let gp = (tdc_residual(x0 + h, u.re(), w.re(), a.re(), x_old.re())
            - tdc_residual(x0 - h, u.re(), w.re(), a.re(), x_old.re()))
            / (2.0 * h);
        let x = S::from(x0) - tdc_residual(S::from(x0), u, w, a, x_old) / gp;

        let nabla = inp.nabla_ad + tdc_nabla_excess(x, u, w);
        let v_conv = v0 * x;
        ConvOutput { nabla, v_conv, d_mix: v_conv * lambda / 3.0, convective: true }
    }
}

impl Convection for Mlt {
    fn solve(&self, inp: &ConvInput) -> ConvOutput {
        self.eval(inp)
    }

    fn solve_ad(&self, inp: &ConvInput<Ad>) -> ConvOutput<Ad> {
        self.eval(inp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad::{DualNum, grad, seed};
    use proptest::prelude::*;

    /// Solar-envelope-like inputs; `rho` controls the efficiency U ∝ 1/ρ².
    fn input(nabla_rad: f64, rho: f64) -> ConvInput {
        ConvInput { nabla_rad, nabla_ad: 0.4, hp: 5e9, g: 5e4, rho, t: 1e5, cp: 3e8, kappa: 1e3, delta: 1.0, tdc: None }
    }

    #[test]
    fn radiative_when_stable() {
        let out = Mlt { alpha: 2.0 }.solve(&input(0.3, 1e-3));
        assert!(!out.convective);
        assert_eq!(out.nabla, 0.3);
        assert_eq!(out.v_conv, 0.0);
    }

    #[test]
    fn efficient_and_inefficient_limits() {
        let mlt = Mlt { alpha: 2.0 };
        // Deep, dense: U → 0 and ∇ → ∇_ad.
        let deep = mlt.solve(&input(2.0, 1.0));
        assert!((deep.nabla - 0.4) / (2.0 - 0.4) < 1e-4, "deep nabla = {}", deep.nabla);
        // Tenuous: U → ∞, radiation carries the flux, ∇ → ∇_rad.
        let thin = mlt.solve(&input(2.0, 1e-12));
        assert!((2.0 - thin.nabla) / (2.0 - 0.4) < 1e-3, "thin nabla = {}", thin.nabla);
    }

    #[test]
    fn time_dependent_limits() {
        let mlt = Mlt { alpha: 2.0 };
        for rho in [1e-12, 1e-8, 1e-4, 1.0] {
            let steady = mlt.solve(&input(2.0, rho));
            // Long step: the steady MLT solution, whatever the starting velocity.
            for v_old in [0.0, 0.5 * steady.v_conv, 3.0 * steady.v_conv] {
                let long = mlt.solve(&ConvInput { tdc: Some(Tdc { v_old, dt: 1e15 }), ..input(2.0, rho) });
                assert!((long.nabla - steady.nabla).abs() < 1e-5 * steady.nabla, "rho {rho}: {} vs {}", long.nabla, steady.nabla);
            }
            // Starting from the steady velocity, any step stays there.
            let same = mlt.solve(&ConvInput { tdc: Some(Tdc { v_old: steady.v_conv, dt: 1.0 }), ..input(2.0, rho) });
            assert!((same.v_conv / steady.v_conv - 1.0).abs() < 1e-8, "rho {rho}");
            // Short step: the velocity stays at its start value. (Short compared with
            // the time the driving needs to change it, τ x_old/W, which for inefficient
            // convection, x ≪ 1, is much shorter than τ.)
            let v_old = 0.3 * steady.v_conv;
            let short = mlt.solve(&ConvInput { tdc: Some(Tdc { v_old, dt: 1e-14 }), ..input(2.0, rho) });
            assert!((short.v_conv / v_old - 1.0).abs() < 1e-3, "rho {rho}: {} vs {v_old}", short.v_conv);
            assert!(
                short.nabla >= steady.nabla * (1.0 - 1e-12) && short.nabla <= 2.0 * (1.0 + 1e-12),
                "rho {rho}: slower convection needs a steeper gradient: {} vs {}",
                short.nabla,
                steady.nabla
            );
        }
    }

    proptest! {
        /// Time-dependent ∇ lies in [∇_ad, ∇_rad], and AD derivatives match finite differences.
        #[test]
        fn tdc_bounds_and_derivatives(w in 1e-4f64..5.0, log_rho in -12.0f64..0.0, log_dt in -2.0f64..10.0, f_old in 0.0f64..3.0) {
            let mlt = Mlt { alpha: 2.0 };
            let base = input(0.4 + w, 10f64.powf(log_rho));
            let v_old = f_old * mlt.solve(&base).v_conv;
            let tdc = Some(Tdc { v_old, dt: 10f64.powf(log_dt) });
            let inp = ConvInput { tdc, ..base };
            let out = mlt.solve(&inp);
            // A start velocity above the steady one may briefly carry flux inwards
            // (∇ > ∇_rad) while it decays, so the upper bound holds only for f_old ≤ 1.
            prop_assert!(out.convective && out.nabla >= 0.4, "nabla {}", out.nabla);
            prop_assert!(f_old > 1.0 || out.nabla <= 0.4 + w * (1.0 + 1e-9), "nabla {} > nabla_rad", out.nabla);
            let (lr, lrho) = ((0.4 + w).ln(), inp.rho.ln());
            let ad_in = ConvInput {
                nabla_rad: seed(lr, 0).exp(), nabla_ad: 0.4.into(), hp: inp.hp.into(), g: inp.g.into(),
                rho: seed(lrho, 1).exp(), t: inp.t.into(), cp: inp.cp.into(), kappa: inp.kappa.into(), delta: 1.0.into(),
                tdc,
            };
            let g = grad(&mlt.solve_ad(&ad_in).nabla);
            let h = 1e-6 * w.min(1.0);
            let f = |a: f64, b: f64| mlt.solve(&ConvInput { nabla_rad: a.exp(), rho: b.exp(), ..inp }).nabla;
            let fd = [(f(lr + h, lrho) - f(lr - h, lrho)) / (2.0 * h), (f(lr, lrho + h) - f(lr, lrho - h)) / (2.0 * h)];
            for i in 0..2 {
                prop_assert!((g[i] - fd[i]).abs() < 1e-4 * (1.0 + fd[i].abs()), "ad {:?} fd {:?}", g, fd);
            }
        }
    }

    proptest! {
        /// ∇_ad ≤ ∇ ≤ ∇_rad, the root solves the cubic, and AD derivatives of ∇ match
        /// finite differences.
        #[test]
        fn bounds_root_and_derivatives(w in 1e-6f64..5.0, log_rho in -12.0f64..0.0, alpha in 1.0f64..3.0) {
            let mlt = Mlt { alpha };
            let inp = input(0.4 + w, 10f64.powf(log_rho));
            let out = mlt.solve(&inp);
            prop_assert!(out.convective && out.nabla >= 0.4 && out.nabla <= 0.4 + w * (1.0 + 1e-12));

            let lambda = alpha * inp.hp;
            let u = 3.0 * A_RAD * C_LIGHT * inp.t.powi(3) / (inp.cp * inp.rho * inp.rho * inp.kappa * lambda * lambda)
                * (8.0 * inp.hp / (inp.g * inp.delta)).sqrt();
            let x = cubic_root(u, w);
            prop_assert!(cubic(x, u, w).abs() <= 1e-12 * (x.powi(3) + u * (w + x * x + u * x)));

            // d∇/d ln ∇_rad and d∇/d ln ρ.
            let (lr, lrho) = ((0.4 + w).ln(), inp.rho.ln());
            let ad_in = ConvInput {
                nabla_rad: seed(lr, 0).exp(), nabla_ad: 0.4.into(), hp: inp.hp.into(), g: inp.g.into(),
                rho: seed(lrho, 1).exp(), t: inp.t.into(), cp: inp.cp.into(), kappa: inp.kappa.into(), delta: 1.0.into(),
                tdc: None,
            };
            let g = grad(&mlt.solve_ad(&ad_in).nabla);
            let h = 1e-6 * w.min(1.0);
            let f = |a: f64, b: f64| mlt.solve(&ConvInput { nabla_rad: a.exp(), rho: b.exp(), ..inp }).nabla;
            let fd = [(f(lr + h, lrho) - f(lr - h, lrho)) / (2.0 * h), (f(lr, lrho + h) - f(lr, lrho - h)) / (2.0 * h)];
            for i in 0..2 {
                prop_assert!((g[i] - fd[i]).abs() < 1e-5 * (1.0 + fd[i].abs()), "ad {:?} fd {:?}", g, fd);
            }
        }
    }
}

//! Generalized (relativistic) Fermi–Dirac integrals and the ideal electron gas.
//!
//!   F_k(η, β) = ∫₀^∞ x^k (1 + βx/2)^{1/2} / (e^{x−η} + 1) dx,   k = 1/2, 3/2, 5/2,
//!
//! with x the kinetic energy in units of kT, η = μ_e/kT (rest mass excluded) and
//! β = kT/m_e c². The density, pressure and kinetic energy density of the electrons are
//! (Cox & Giuli §24)
//!
//!   n_e = K β^{3/2} (F_{1/2} + β F_{3/2}),
//!   P_e = (2/3) K m_e c² β^{5/2} (F_{3/2} + β F_{5/2}/2),
//!   U_e = K m_e c² β^{5/2} (F_{3/2} + β F_{5/2}),       K = 8π√2 (m_e c/h)³,
//!
//! valid at any degeneracy and up to mildly relativistic temperatures (pairs are not
//! included, which is fine below T ≈ 10⁹ K).
//!
//! The integrals are evaluated by Gaussian quadrature, generically in the number type:
//! - η < −2: one generalized Gauss–Laguerre rule with weight x^{1/2} e^{−x};
//! - otherwise Gauss–Legendre panels with breaks at η − 30, η ∓ 6, η ∓ 2
//!   (those > 2), so that the Fermi edge, whose poles lie at x = η ± iπ, is always resolved. The
//!   panel touching x = 0 uses x = t² to remove the √x endpoint singularity. A
//!   Gauss–Laguerre tail beyond η + 6 completes the integral.
//!
//! The nodes depend on η only through its value, and derivatives in (η, β) are those
//! of the integrand at fixed nodes, computed analytically alongside the values: they
//! are as accurate as the values, about 10⁻¹⁴ relative.

use std::sync::OnceLock;

use nalgebra::{DMatrix, SymmetricEigen};

use crate::ad::Real;
use crate::constants::{C_LIGHT, H_PLANCK, K_B, M_E};

/// Below this η the single Gauss–Laguerre rule is used.
const ETA_FAST: f64 = -2.0;

struct Rule {
    x: Vec<f64>,
    w: Vec<f64>,
    /// e^{−x} at the nodes (used by the Laguerre rules).
    emx: Vec<f64>,
}

/// Gauss rule from the three-term recurrence of its orthogonal polynomials
/// (Golub–Welsch): nodes are the eigenvalues of the Jacobi matrix and the weights
/// μ₀ v₀² from the first components of its eigenvectors.
fn golub_welsch(diag: &[f64], off: &[f64], mu0: f64) -> Rule {
    let n = diag.len();
    let mut jac = DMatrix::zeros(n, n);
    for i in 0..n {
        jac[(i, i)] = diag[i];
        if i + 1 < n {
            jac[(i, i + 1)] = off[i];
            jac[(i + 1, i)] = off[i];
        }
    }
    let eig = SymmetricEigen::new(jac);
    let mut pairs: Vec<(f64, f64)> =
        (0..n).map(|i| (eig.eigenvalues[i], mu0 * eig.eigenvectors[(0, i)].powi(2))).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    Rule {
        x: pairs.iter().map(|p| p.0).collect(),
        w: pairs.iter().map(|p| p.1).collect(),
        emx: pairs.iter().map(|p| (-p.0).exp()).collect(),
    }
}

/// Gauss–Legendre on [−1, 1].
fn legendre(n: usize) -> Rule {
    let off: Vec<f64> = (1..n).map(|i| i as f64 / ((4 * i * i - 1) as f64).sqrt()).collect();
    golub_welsch(&vec![0.0; n], &off, 2.0)
}

/// Generalized Gauss–Laguerre for the weight x^α e^{−x} on [0, ∞); `gamma` = Γ(α + 1).
fn laguerre(n: usize, alpha: f64, gamma: f64) -> Rule {
    let diag: Vec<f64> = (0..n).map(|i| 2.0 * i as f64 + alpha + 1.0).collect();
    let off: Vec<f64> = (1..n).map(|i| (i as f64 * (i as f64 + alpha)).sqrt()).collect();
    golub_welsch(&diag, &off, gamma)
}

struct Rules {
    /// Weight x^{1/2} e^{−x}, for the non-degenerate regime.
    lag_half: Rule,
    /// Weight e^{−x}, for the tail beyond the Fermi edge.
    lag: Rule,
    /// Panels away from the Fermi edge, including the degenerate bulk.
    gl_bulk: Rule,
    /// Panels at the Fermi edge.
    gl_edge: Rule,
}

fn rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(|| Rules {
        lag_half: laguerre(32, 0.5, 0.5 * std::f64::consts::PI.sqrt()),
        lag: laguerre(24, 0.0, 1.0),
        gl_bulk: legendre(32),
        gl_edge: legendre(16),
    })
}

/// 1/(e^d + 1), without overflow.
fn fermi(d: f64) -> f64 {
    if d > 0.0 {
        let q = (-d).exp();
        q / (q + 1.0)
    } else {
        1.0 / (d.exp() + 1.0)
    }
}

/// Value, gradient and Hessian of a function of (η, β).
#[derive(Debug, Clone, Copy, Default)]
struct Jet2 {
    v: f64,
    /// ∂η, ∂β
    g: [f64; 2],
    /// ∂ηη, ∂ηβ, ∂ββ
    h: [f64; 3],
}

impl Jet2 {
    /// β^p as a jet in (η, β).
    fn beta_pow(beta: f64, p: f64) -> Self {
        let v = beta.powf(p);
        Self { v, g: [0.0, p * v / beta], h: [0.0, 0.0, p * (p - 1.0) * v / (beta * beta)] }
    }

    fn scale(self, c: f64) -> Self {
        Self { v: self.v * c, g: self.g.map(|x| x * c), h: self.h.map(|x| x * c) }
    }

    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            g: [self.g[0] + o.g[0], self.g[1] + o.g[1]],
            h: [self.h[0] + o.h[0], self.h[1] + o.h[1], self.h[2] + o.h[2]],
        }
    }

    fn mul(self, o: Self) -> Self {
        let (a, b) = (self, o);
        Self {
            v: a.v * b.v,
            g: [a.g[0] * b.v + a.v * b.g[0], a.g[1] * b.v + a.v * b.g[1]],
            h: [
                a.h[0] * b.v + 2.0 * a.g[0] * b.g[0] + a.v * b.h[0],
                a.h[1] * b.v + a.g[0] * b.g[1] + a.g[1] * b.g[0] + a.v * b.h[1],
                a.h[2] * b.v + 2.0 * a.g[1] * b.g[1] + a.v * b.h[2],
            ],
        }
    }

    /// f(η₀ + dη, β₀ + dβ) to second order. Exact for the dual numbers used here:
    /// within one nesting level infinitesimals square to zero, so only mixed
    /// second derivatives between the two levels survive.
    fn compose<S: Real>(&self, de: S, db: S) -> S {
        de * self.g[0]
            + db * self.g[1]
            + (de * de * self.h[0] + db * db * self.h[2]) * 0.5
            + de * db * self.h[1]
            + self.v
    }
}

/// Integration point: node x, weight `w` (everything but g(x) and the Fermi factor's
/// η-dependence) and the Fermi occupation f = 1/(e^{x−η} + 1) there. The integrand's
/// η-dependence is that of f, so ∂_η → f(1−f), ∂²_η → f(1−f)(1−2f) relative factors.
fn add_point(acc: &mut [Jet2; 3], x: f64, w: f64, f: f64, beta: f64, order: usize) {
    let g = (1.0 + 0.5 * beta * x).sqrt();
    let v = w * g;
    let mut jet = Jet2 { v, ..Default::default() };
    if order >= 1 {
        let d1 = 1.0 - f;
        let gb = w * x / (4.0 * g);
        jet.g = [v * d1, gb];
        if order >= 2 {
            jet.h = [v * d1 * (1.0 - 2.0 * f), gb * d1, -w * x * x / (16.0 * g * g * g)];
        }
    }
    let mut xk = 1.0;
    for a in acc.iter_mut() {
        a.v += xk * jet.v;
        for i in 0..2 {
            a.g[i] += xk * jet.g[i];
        }
        for i in 0..3 {
            a.h[i] += xk * jet.h[i];
        }
        xk *= x;
    }
}

/// Jets of [F_{1/2}, F_{3/2}, F_{5/2}] at (η, β), to the given derivative order.
/// The last result is cached per thread: the chord iterations of the EOS evaluate
/// repeatedly at the same real point.
fn fermi_dirac_jets(eta: f64, beta: f64, order: usize) -> [Jet2; 3] {
    type Cache = Option<((f64, f64, usize), [Jet2; 3])>;
    thread_local! {
        static LAST: std::cell::Cell<Cache> = const { std::cell::Cell::new(None) };
    }
    if let Some((key, jets)) = LAST.get()
        && key.0 == eta
        && key.1 == beta
        && key.2 >= order
    {
        return jets;
    }
    let jets = fermi_dirac_jets_uncached(eta, beta, order);
    LAST.set(Some(((eta, beta, order), jets)));
    jets
}

fn fermi_dirac_jets_uncached(eta: f64, beta: f64, order: usize) -> [Jet2; 3] {
    let r = rules();
    let mut acc = [Jet2::default(); 3];
    if eta < ETA_FAST {
        // ∫ x^{1/2} e^{−x} · x^{k−1/2} g(x) e^x f(x) dx, with e^x f = e^η/(1 + q) and
        // f = q/(1 + q), q = e^{η−x} < 1.
        let ee = eta.exp();
        for i in 0..r.lag_half.x.len() {
            let q = ee * r.lag_half.emx[i];
            let inv = 1.0 / (1.0 + q);
            add_point(&mut acc, r.lag_half.x[i], r.lag_half.w[i] * ee * inv, q * inv, beta, order);
        }
        return acc;
    }
    // Panels in x; integrand x^{1/2} g(x) f(x) · x^{k−1/2}.
    let mut breaks = vec![0.0];
    // Breaks closer than 2 to the origin are dropped: the panel after them would be
    // integrated in x right next to the √x singularity.
    for c in [eta - 30.0, eta - 6.0, eta - 2.0, eta + 2.0, eta + 6.0] {
        if c > 2.0 {
            breaks.push(c);
        }
    }
    for (i, pair) in breaks.windows(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        let near_edge = (a - eta).abs() < 6.5 && (b - eta).abs() < 6.5;
        // The panel at the origin may contain the Fermi edge as well: always 32 points.
        let rule = if near_edge && i > 0 { &r.gl_edge } else { &r.gl_bulk };
        for (&u, &w) in rule.x.iter().zip(&rule.w) {
            let (x, wx) = if i == 0 {
                // x = t², dx = 2t dt, t ∈ [0, √b]; x^{1/2} dx = 2t² dt.
                let tb = b.sqrt();
                let t = 0.5 * tb * (u + 1.0);
                (t * t, w * 0.5 * tb * 2.0 * t * t)
            } else {
                let x = a + 0.5 * (b - a) * (u + 1.0);
                (x, w * 0.5 * (b - a) * x.sqrt())
            };
            let f = fermi(x - eta);
            add_point(&mut acc, x, wx * f, f, beta, order);
        }
    }
    // Tail x = c + y: e^{−y} · x^{1/2} g(x) x^{k−1/2} e^y f(x).
    let c = *breaks.last().unwrap();
    // e^y f = E/(1 + q), f = q/(1 + q) with q = E e^{−y} ≤ e^{−6}, E = e^{η−c}.
    let ee = (eta - c).exp();
    for i in 0..r.lag.x.len() {
        let x = c + r.lag.x[i];
        let q = ee * r.lag.emx[i];
        let inv = 1.0 / (1.0 + q);
        add_point(&mut acc, x, r.lag.w[i] * x.sqrt() * ee * inv, q * inv, beta, order);
    }
    acc
}

/// [F_{1/2}, F_{3/2}, F_{5/2}] at (η, β).
///
/// The quadrature runs in f64, carrying analytic first and second derivatives in
/// (η, β), which are then composed with the dual parts of the arguments. Supports
/// up to two levels of dual numbers (all the EOS uses).
pub fn fermi_dirac<S: Real>(eta: S, beta: S) -> [S; 3] {
    let order = <S as num_dual::DualNum>::NDERIV;
    debug_assert!(order <= 2, "fermi_dirac supports at most two nested dual levels");
    let (e0, b0) = (eta.re(), beta.re());
    let jets = fermi_dirac_jets(e0, b0, order);
    if order == 0 {
        return jets.map(|j| S::from(j.v));
    }
    let (de, db) = (eta - e0, beta - b0);
    jets.map(|j| j.compose(de, db))
}

/// Ideal electron gas at degeneracy η and temperature T.
#[derive(Debug, Clone, Copy)]
pub struct ElectronGas<S> {
    /// Number density [cm⁻³].
    pub n: S,
    /// Pressure [dyn cm⁻²].
    pub p: S,
    /// Kinetic energy density [erg cm⁻³].
    pub u: S,
}

const MC2: f64 = M_E * C_LIGHT * C_LIGHT;

/// K = 8π√2 (m_e c/h)³ [cm⁻³].
fn k_n() -> f64 {
    8.0 * std::f64::consts::PI * std::f64::consts::SQRT_2 * (M_E * C_LIGHT / H_PLANCK).powi(3)
}

/// The electron gas; like `fermi_dirac`, evaluated as f64 jets in (η, β) composed
/// once with the dual parts of the arguments (at most two nested dual levels).
pub fn electron_gas<S: Real>(eta: S, t: S) -> ElectronGas<S> {
    let order = <S as num_dual::DualNum>::NDERIV;
    debug_assert!(order <= 2, "electron_gas supports at most two nested dual levels");
    let beta = t * (K_B / MC2);
    let (e0, b0) = (eta.re(), beta.re());
    let [f12, f32, f52] = fermi_dirac_jets(e0, b0, order);
    let b = Jet2 { v: b0, g: [0.0, 1.0], h: [0.0; 3] };
    let (b32, b52) = (Jet2::beta_pow(b0, 1.5), Jet2::beta_pow(b0, 2.5));
    let k = k_n();
    let n = b32.mul(f12.add(b.mul(f32))).scale(k);
    let p = b52.mul(f32.add(b.mul(f52).scale(0.5))).scale(k * MC2 * 2.0 / 3.0);
    let u = b52.mul(f32.add(b.mul(f52))).scale(k * MC2);
    if order == 0 {
        return ElectronGas { n: S::from(n.v), p: S::from(p.v), u: S::from(u.v) };
    }
    let (de, db) = (eta - e0, beta - b0);
    ElectronGas { n: n.compose(de, db), p: p.compose(de, db), u: u.compose(de, db) }
}

/// Starting value of η for electrons of pressure `p` at temperature `t`: the
/// non-degenerate value from n_e = P/kT when that is small, else the cold degenerate
/// value from P = (2/5) n_e E_F (non-relativistic). Only a guess for Newton.
pub fn eta_guess(p: f64, t: f64) -> f64 {
    let beta = t * K_B / MC2;
    let k = k_n();
    // Non-degenerate: n_e = K β^{3/2} Γ(3/2) e^η.
    let eta_nd = (p / (K_B * t) / (k * beta.powf(1.5) * 0.5 * std::f64::consts::PI.sqrt())).ln();
    if eta_nd < 0.0 {
        return eta_nd;
    }
    // Degenerate: P = (2/3) K mc² β^{5/2} (2/5) η^{5/2}.
    let eta_d = (p / (k * MC2 * beta.powf(2.5) * 4.0 / 15.0)).powf(0.4);
    eta_nd.max(eta_d.min(eta_nd.exp()))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use num_dual::Dual64;
    use proptest::prelude::*;
    use std::f64::consts::PI;

    /// Brute-force reference: composite 8-point Gauss–Legendre on panels of width 1/4
    /// (in t = √x near the origin) up to max(η, 0) + 60, then the Laguerre tail.
    fn reference(eta: f64, beta: f64) -> [f64; 3] {
        let gl = legendre(8);
        let mut acc = [0.0; 3];
        let f = |x: f64| {
            let fe = if x - eta > 0.0 {
                let q = (eta - x).exp();
                q / (1.0 + q)
            } else {
                1.0 / (1.0 + (x - eta).exp())
            };
            fe * (1.0 + 0.5 * beta * x).sqrt()
        };
        let top = eta.max(0.0) + 60.0;
        // [0, 1] in t ∈ [0, 1].
        let nt = 16;
        for j in 0..nt {
            let (a, b) = (j as f64 / nt as f64, (j + 1) as f64 / nt as f64);
            for (&u, &w) in gl.x.iter().zip(&gl.w) {
                let t = a + 0.5 * (b - a) * (u + 1.0);
                let x = t * t;
                let ww = w * 0.5 * (b - a) * 2.0 * t * x.sqrt() * f(x);
                acc[0] += ww;
                acc[1] += ww * x;
                acc[2] += ww * x * x;
            }
        }
        let n = ((top - 1.0) * 4.0).ceil() as usize;
        let h = (top - 1.0) / n as f64;
        for j in 0..n {
            let a = 1.0 + j as f64 * h;
            for (&u, &w) in gl.x.iter().zip(&gl.w) {
                let x = a + 0.5 * h * (u + 1.0);
                let ww = w * 0.5 * h * x.sqrt() * f(x);
                acc[0] += ww;
                acc[1] += ww * x;
                acc[2] += ww * x * x;
            }
        }
        // Beyond top, f(x) ≈ e^{η−x} g(x) to 1e-26 relative.
        let lag = laguerre(40, 0.0, 1.0);
        for (&y, &w) in lag.x.iter().zip(&lag.w) {
            let x = top + y;
            let ww = w * (eta - top).exp() * (1.0 + 0.5 * beta * x).sqrt() * x.sqrt();
            acc[0] += ww;
            acc[1] += ww * x;
            acc[2] += ww * x * x;
        }
        acc
    }

    pub fn reference_pub(eta: f64, beta: f64) -> [f64; 3] {
        reference(eta, beta)
    }

    fn rel(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs()
    }

    #[test]
    fn rules_integrate_polynomials() {
        let r = rules();
        // ∫ x^{1/2} e^{-x} x^3 = Γ(9/2); ∫_{-1}^{1} u^30 = 2/31; ∫ e^{-x} x^20 = 20!.
        let s: f64 = r.lag_half.x.iter().zip(&r.lag_half.w).map(|(x, w)| w * x.powi(3)).sum();
        assert!(rel(s, 11.631_728_396_567_45) < 1e-13, "{s}");
        let s: f64 = r.gl_bulk.x.iter().zip(&r.gl_bulk.w).map(|(x, w)| w * x.powi(30)).sum();
        assert!(rel(s, 2.0 / 31.0) < 1e-13, "{s}");
        let s: f64 = r.lag.x.iter().zip(&r.lag.w).map(|(x, w)| w * x.powi(20)).sum();
        assert!(rel(s, 2.432_902_008_176_64e18) < 1e-12, "{s}");
    }

    #[test]
    fn complete_integrals_at_zero() {
        // β = 0, η = 0: F_k(0) = Γ(k+1)(1 − 2^{−k}) ζ(k+1).
        let f = fermi_dirac(0.0, 0.0);
        let exact = [
            0.886_226_925_452_758 * (1.0 - 2f64.powf(-0.5)) * 2.612_375_348_685_488,
            1.329_340_388_179_137 * (1.0 - 2f64.powf(-1.5)) * 1.341_487_257_250_917,
            3.323_350_970_447_843 * (1.0 - 2f64.powf(-2.5)) * 1.126_733_867_317_057,
        ];
        for k in 0..3 {
            assert!(rel(f[k], exact[k]) < 1e-13, "k={k}: {} vs {}", f[k], exact[k]);
        }
    }

    #[test]
    fn nondegenerate_and_sommerfeld_limits() {
        // η → −∞: F_k = Γ(k+1) e^η (1 − e^η/2^{k+1} + …).
        let eta = -20.0f64;
        let f = fermi_dirac(eta, 0.0);
        for (k, gamma) in [0.886_226_925_452_758, 1.329_340_388_179_137, 3.323_350_970_447_843].iter().enumerate() {
            let exact = gamma * eta.exp() * (1.0 - eta.exp() / 2f64.powf(k as f64 + 1.5));
            assert!(rel(f[k], exact) < 1e-13, "k={k}");
        }
        // η ≫ 1 (Sommerfeld): F_{1/2} = (2/3)η^{3/2}[1 + Σ_n c_n η^{−2n}] with
        // c_n = 2 (3/2)(1/2)…(5/2 − 2n) (1 − 2^{1−2n}) ζ(2n).
        let eta = 200.0f64;
        let f = fermi_dirac(eta, 0.0);
        let c = [PI * PI / 8.0, 7.0 * PI.powi(4) / 640.0, 2.0 * 4.921_875 * (1.0 - 2f64.powi(-5)) * PI.powi(6) / 945.0];
        let exact = 2.0 / 3.0 * eta.powf(1.5) * (1.0 + c[0] / eta.powi(2) + c[1] / eta.powi(4) + c[2] / eta.powi(6));
        assert!(rel(f[0], exact) < 1e-12, "{} vs {exact}", f[0]);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(300))]

        /// Agreement with the brute-force reference across degeneracy, including the
        /// switch between rules and the changes of panel layout.
        #[test]
        fn matches_reference(eta in -60.0f64..300.0, log_beta in -6.0f64..-0.5) {
            let beta = 10f64.powf(log_beta);
            let f = fermi_dirac(eta, beta);
            let r = reference(eta, beta);
            for k in 0..3 {
                prop_assert!(rel(f[k], r[k]) < 2e-13, "k={} eta={} beta={}: {:e} vs {:e}", k, eta, beta, f[k], r[k]);
            }
        }

        /// The electron gas is an exact (quadrature-level) thermodynamic system:
        /// n = (1/kT) ∂P/∂η|_T and U = T ∂P/∂T|_η − P.
        #[test]
        fn electron_gas_is_consistent(eta in -40.0f64..2000.0, log_t in 5.0f64..9.0) {
            let t = 10f64.powf(log_t);
            let de = electron_gas(Dual64::from_re(eta).derivative(), Dual64::from(t));
            let dt = electron_gas(Dual64::from(eta), Dual64::from_re(t).derivative());
            prop_assert!(rel(de.p.eps / (K_B * t), de.n.re) < 1e-12, "n");
            prop_assert!(rel(t * dt.p.eps - dt.p.re, dt.u.re) < 1e-12, "u");
        }
    }

    #[test]
    fn cold_degenerate_limit() {
        // T → 0 at fixed Fermi energy: Chandrasekhar's n_e = (8π/3)(p_F/h)³ and
        // P = (π m⁴c⁵/3h³)[x(2x²−3)√(1+x²) + 3 asinh x], x = p_F/m_e c.
        for x in [0.1f64, 1.0, 3.0] {
            let e_f = MC2 * ((1.0 + x * x).sqrt() - 1.0);
            let t = e_f / K_B / 2.0e4;
            let gas = electron_gas(e_f / (K_B * t), t);
            let lam = H_PLANCK / (M_E * C_LIGHT);
            let n = 8.0 * PI / 3.0 * (x / lam).powi(3);
            let p = PI * MC2 / (3.0 * lam.powi(3)) * (x * (2.0 * x * x - 3.0) * (1.0 + x * x).sqrt() + 3.0 * x.asinh());
            assert!(rel(gas.n, n) < 1e-6, "x={x}: n {} vs {n}", gas.n);
            assert!(rel(gas.p, p) < 1e-6, "x={x}: P {} vs {p}", gas.p);
        }
    }

    #[test]
    fn guess_is_reasonable() {
        for (eta, t) in [(-10.0, 1e7), (0.5, 1e7), (30.0, 1e7), (500.0, 1e6), (5000.0, 1e6)] {
            let p = electron_gas(eta, t).p;
            let g = eta_guess(p, t);
            assert!((g - eta).abs() < 0.5 * eta.abs().max(2.0), "eta {eta}: guess {g}");
        }
    }
}

#[cfg(test)]
mod diag {
    use super::*;
    #[test]
    #[ignore = "diagnostic"]
    fn error_scan() {
        for beta in [0.0, 1e-3, 0.3] {
            for eta in [-30.0, -5.0, -2.5, -2.01, -1.99, -1.0, 0.0, 1.9, 2.1, 4.0, 5.9, 6.1, 10.0, 25.0, 29.9, 30.1, 31.0, 36.1, 50.0, 100.0, 1000.0] {
                let f = fermi_dirac(eta, beta);
                let r = super::tests::reference_pub(eta, beta);
                let e: Vec<String> = (0..3).map(|k| format!("{:8.1e}", (f[k] - r[k]).abs() / r[k])).collect();
                println!("beta {beta:6.0e} eta {eta:7.2}: {}", e.join(" "));
            }
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use num_dual::Dual64;
    #[test]
    #[ignore = "timing"]
    fn fermi_timing() {
        for eta in [-10.0, -1.0, 10.0, 300.0] {
            let n = 200_000;
            let t0 = std::time::Instant::now();
            let mut acc = 0.0;
            for i in 0..n {
                acc += fermi_dirac(eta + 1e-9 * i as f64, 1e-3)[0];
            }
            let a = t0.elapsed().as_secs_f64() / n as f64 * 1e6;
            let t0 = std::time::Instant::now();
            for i in 0..n {
                acc += fermi_dirac(Dual64::from_re(eta + 1e-9 * i as f64).derivative(), Dual64::from(1e-3))[0].re;
            }
            let b = t0.elapsed().as_secs_f64() / n as f64 * 1e6;
            type N = num_dual::DualSVec<crate::ad::Ad, 2>;
            let t0 = std::time::Instant::now();
            for i in 0..n {
                let e = N::from_re(crate::ad::seed(eta + 1e-9 * i as f64, 0)).derivative(0);
                let b = N::from_re(crate::ad::seed(1e-3, 1)).derivative(1);
                acc += electron_gas(e, b).p.re.re;
            }
            let c = t0.elapsed().as_secs_f64() / n as f64 * 1e6;
            println!("eta {eta}: f64 {a:.3} us, dual {b:.3} us, nested gas {c:.3} us ({acc:.1})");
        }
    }
}

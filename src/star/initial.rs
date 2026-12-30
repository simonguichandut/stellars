//! Construction of the starting model: either an n = 3 polytrope relaxed with frozen
//! composition into thermal equilibrium (a homogeneous ZAMS model), or a fully
//! convective n = 1.5 polytrope on the pre-main sequence, relaxed by contraction.

use super::structure::{self, NewtonOptions, StepContext};
use super::{Mesh, Physics, Star};
use crate::composition::Composition;
use crate::config::Config;
use crate::constants::*;
use crate::eos::Eos;

/// Tabulated Lane–Emden solution.
pub struct LaneEmden {
    pub n: f64,
    xi: Vec<f64>,
    theta: Vec<f64>,
    /// μ(ξ) = −ξ² θ'
    mu: Vec<f64>,
    pub xi1: f64,
    pub mu1: f64,
}

impl LaneEmden {
    pub fn solve(n: f64) -> Self {
        let h = 1.0e-4;
        let mut xi: f64 = 1.0e-4;
        let mut th = 1.0 - xi * xi / 6.0 + n * xi.powi(4) / 120.0;
        let mut dth = -xi / 3.0 + n * xi.powi(3) / 30.0;
        let f = |x: f64, t: f64, dt: f64| -> (f64, f64) { (dt, -t.max(0.0).powf(n) - 2.0 * dt / x) };
        let (mut xs, mut ts, mut ms) = (vec![0.0, xi], vec![1.0, th], vec![0.0, -xi * xi * dth]);
        loop {
            let (k1a, k1b) = f(xi, th, dth);
            let (k2a, k2b) = f(xi + h / 2.0, th + h / 2.0 * k1a, dth + h / 2.0 * k1b);
            let (k3a, k3b) = f(xi + h / 2.0, th + h / 2.0 * k2a, dth + h / 2.0 * k2b);
            let (k4a, k4b) = f(xi + h, th + h * k3a, dth + h * k3b);
            let th_new = th + h / 6.0 * (k1a + 2.0 * k2a + 2.0 * k3a + k4a);
            let dth_new = dth + h / 6.0 * (k1b + 2.0 * k2b + 2.0 * k3b + k4b);
            if th_new <= 0.0 {
                // Linear interpolation for the first zero.
                let frac = th / (th - th_new);
                let xi1 = xi + frac * h;
                let dth1 = dth + frac * (dth_new - dth);
                let mu1 = -xi1 * xi1 * dth1;
                xs.push(xi1);
                ts.push(0.0);
                ms.push(mu1);
                return Self { n, xi: xs, theta: ts, mu: ms, xi1, mu1 };
            }
            xi += h;
            th = th_new;
            dth = dth_new;
            xs.push(xi);
            ts.push(th);
            ms.push(-xi * xi * dth);
        }
    }

    /// (ξ, θ) at fractional mass q.
    pub fn at_q(&self, q: f64, one_minus_q: f64) -> (f64, f64) {
        if one_minus_q < 1.0e-6 {
            // Near the surface θ ≈ ω (ξ1 − ξ) with ω = μ1/ξ1², so
            // 1 − q ≈ ω^{n−1} (ξ1 − ξ)^{n+1} / (n + 1).
            let omega = self.mu1 / (self.xi1 * self.xi1);
            let np1 = self.n + 1.0;
            let d = (one_minus_q * np1 / omega.powf(self.n - 1.0)).powf(1.0 / np1);
            return (self.xi1 - d, omega * d);
        }
        let target = q * self.mu1;
        let i = self.mu.partition_point(|&m| m < target).clamp(1, self.mu.len() - 1);
        let f = (target - self.mu[i - 1]) / (self.mu[i] - self.mu[i - 1]);
        (
            self.xi[i - 1] + f * (self.xi[i] - self.xi[i - 1]),
            self.theta[i - 1] + f * (self.theta[i] - self.theta[i - 1]),
        )
    }

}

/// Temperature such that ρ_EOS(P, T) = ρ.
fn temperature_for(eos: &dyn Eos, p: f64, rho: f64, comp: &Composition) -> f64 {
    let (mut lo, mut hi) = (2.0e3f64.ln(), 1.0e9f64.ln());
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let too_hot = match eos.state(p.ln(), mid, comp) {
            Ok(s) => s.rho < rho,
            Err(_) => true,
        };
        if too_hot { hi = mid } else { lo = mid }
    }
    (0.5 * (lo + hi)).exp()
}

/// Central density and pressure of a polytrope of index n, mass M and radius R.
fn polytrope_centre(le: &LaneEmden, mass: f64, radius: f64) -> (f64, f64) {
    let rho_c = mass / (FOUR_PI * radius.powi(3)) * le.xi1.powi(3) / le.mu1;
    let p_c = FOUR_PI * G * rho_c * rho_c * (radius / le.xi1).powi(2) / (le.n + 1.0);
    (rho_c, p_c)
}

/// Build the polytropic starting guess (not yet a solution of the structure equations).
pub fn polytrope(cfg: &Config, phys: &Physics) -> Star {
    let nm = &cfg.numerics;
    let mesh = Mesh::new(nm.n_zones, nm.q_center, nm.surface_dq, nm.mesh_bulk_weight);
    let n = mesh.len();
    let mass = cfg.star.mass_msun * MSUN;
    let comp0 = Composition::scaled_solar(cfg.star.x(), cfg.star.z, cfg.star.x_he3);
    let eos = phys.eos.as_ref();

    let (le, radius, l_guess, l_shape): (LaneEmden, f64, f64, fn(f64) -> f64) = if cfg.star.pre_ms {
        // Fully convective: n = 1.5, with R chosen for the central temperature
        // (T_c ∝ 1/R for an ideal gas; a few secant steps in ln R).
        let le = LaneEmden::solve(1.5);
        let t_c = |r: f64| {
            let (rho_c, p_c) = polytrope_centre(&le, mass, r);
            temperature_for(eos, p_c, rho_c, &comp0)
        };
        let target = cfg.star.pre_ms_t_center;
        let mut r = 0.54 * G * mass * 0.6 / (N_A * K_B * target);
        for _ in 0..30 {
            let ratio = t_c(r) / target;
            if (ratio - 1.0).abs() < 1e-6 {
                break;
            }
            r *= ratio;
        }
        // Luminosity of a Hayashi-track star with T_eff ≈ 4000 K, released uniformly
        // in mass by contraction.
        let l = FOUR_PI * r * r * SIGMA_SB * 4000f64.powi(4) / LSUN;
        (le, r, l, |q| q)
    } else {
        (LaneEmden::solve(3.0), cfg.star.r_guess_rsun * RSUN, 0.7, |q| 1.0 - (-q / 0.15).exp())
    };
    let (rho_c, p_c) = polytrope_centre(&le, mass, radius);

    let mut omq = vec![0.0; n];
    for k in (0..n - 1).rev() {
        omq[k] = omq[k + 1] + mesh.dq[k];
    }
    // Pre-main sequence: Eddington photospheric pressure (2/3) g/κ with κ ≈ 10⁻³
    // (H⁻ near 4000 K); the polytrope's outer pressures are floored at it.
    let p_phot = (2.0 / 3.0) * G * mass / (radius * radius) / 1.0e-3;
    let mut y = Vec::with_capacity(n);
    for k in 0..n - 1 {
        let (xi, theta) = le.at_q(mesh.q[k], omq[k]);
        let r = radius * xi / le.xi1;
        let mut rho = rho_c * theta.powf(le.n);
        let mut p = p_c * theta.powf(le.n + 1.0);
        if cfg.star.pre_ms && p < 2.0 * p_phot {
            // Isothermal-like continuation near the surface, at the density the
            // polytrope's p/ρ gives.
            rho *= 2.0 * p_phot / p;
            p = 2.0 * p_phot;
        }
        let t = temperature_for(eos, p, rho, &comp0);
        let l = l_guess * l_shape(mesh.q[k]);
        y.push([r.ln(), p.ln(), t.ln(), l]);
    }
    // Photosphere guess.
    let prev = y[n - 2];
    let t_s = (l_guess * LSUN / (FOUR_PI * radius * radius * SIGMA_SB)).powf(0.25);
    let ln_p_s = if cfg.star.pre_ms { p_phot.ln() } else { prev[1] - 2.0 };
    y.push([radius.ln(), ln_p_s, t_s.ln(), l_guess]);

    Star { mesh, mass, age: 0.0, model: 0, y, comp: vec![comp0; n], states: Vec::new() }
}

/// Relax the starting model into thermal equilibrium with frozen composition,
/// using pseudo-evolution with ε_grav and a growing timestep.
pub fn relax_to_zams(star: &mut Star, phys: &Physics, cfg: &Config, level: log::Level) -> anyhow::Result<()> {
    let opts = NewtonOptions {
        max_iter: 100,
        tol: cfg.numerics.newton_tol,
        max_dln: 0.3,
        ..Default::default()
    };
    let mut dt = if star.states.is_empty() { 1.0 } else { 1.0e6 } * YEAR;
    for step in 0..400 {
        let old = star.y.clone();
        let ctx = StepContext { mesh: &star.mesh, mass: star.mass, comp: &star.comp, old: Some(&old), dt, du_comp: None, old_v_conv: None, envelope_dt: None };
        let mut y = star.y.clone();
        match structure::solve(phys, &ctx, &mut y, &opts) {
            Ok((states, iters)) => {
                star.y = y;
                star.states = states;
                let l_nuc = star.integrate(|s| s.eps_nuc);
                let l = star.luminosity();
                let mismatch = (l_nuc / l - 1.0).abs();
                log::log!(
                    level,
                    "relax {step:3}: dt={:.2e} yr  iters={iters:2}  L={:.4} Lsun  Lnuc/L={:.4}  R={:.4} Rsun  Tc={:.4e}",
                    dt / YEAR,
                    l / LSUN,
                    l_nuc / l,
                    star.radius() / RSUN,
                    star.center().t
                );
                if mismatch < 1.0e-3 && dt > 1.0e8 * YEAR {
                    return Ok(());
                }
                dt *= if iters < 8 { 2.0 } else { 1.3 };
            }
            Err(e) => {
                log::log!(level, "relax {step:3}: dt={:.2e} yr failed: {e}", dt / YEAR);
                dt /= 4.0;
                anyhow::ensure!(dt > 1.0e-6 * YEAR, "relaxation failed: {e}");
            }
        }
    }
    anyhow::bail!("relaxation did not reach thermal equilibrium")
}

/// Relax a pre-main-sequence starting guess by pseudo-evolution with frozen
/// composition (no burning to speak of at T_c ~ 10⁶ K): steps grow from 1 yr until
/// they reach 10⁻³ of the Kelvin–Helmholtz time GM²/(RL), by which point the
/// luminosity profile is set by the contraction itself. The age then restarts at 0.
pub fn relax_pre_ms(star: &mut Star, phys: &Physics, cfg: &Config, level: log::Level) -> anyhow::Result<()> {
    let opts = NewtonOptions { max_iter: 100, tol: cfg.numerics.newton_tol, max_dln: 0.3, ..Default::default() };
    let mut dt = YEAR;
    for step in 0..400 {
        let old = star.y.clone();
        let ctx = StepContext { mesh: &star.mesh, mass: star.mass, comp: &star.comp, old: Some(&old), dt, du_comp: None, old_v_conv: None, envelope_dt: None };
        let mut y = star.y.clone();
        match structure::solve(phys, &ctx, &mut y, &opts) {
            Ok((states, iters)) => {
                star.y = y;
                star.states = states;
                let (l, r) = (star.luminosity(), star.radius());
                let t_kh = G * star.mass * star.mass / (r * l);
                log::log!(
                    level,
                    "pre-MS relax {step:3}: dt={:.2e} yr  iters={iters:2}  L={:.4} Lsun  R={:.4} Rsun  Tc={:.4e}  t_KH={:.2e} yr",
                    dt / YEAR,
                    l / LSUN,
                    r / RSUN,
                    star.center().t,
                    t_kh / YEAR
                );
                if dt > 1.0e-3 * t_kh {
                    star.age = 0.0;
                    return Ok(());
                }
                dt *= if iters < 8 { 1.5 } else { 1.2 };
            }
            Err(e) => {
                log::log!(level, "pre-MS relax {step:3}: dt={:.2e} yr failed: {e}", dt / YEAR);
                dt /= 4.0;
                anyhow::ensure!(dt > 1.0e-6 * YEAR, "pre-main-sequence relaxation failed: {e}");
            }
        }
    }
    anyhow::bail!("pre-main-sequence relaxation did not settle")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_emden_n1_matches_analytic() {
        // θ = sin ξ / ξ, ξ1 = π, μ1 = π.
        let le = LaneEmden::solve(1.0);
        assert!((le.xi1 - std::f64::consts::PI).abs() < 1e-4, "xi1 = {}", le.xi1);
        assert!((le.mu1 - std::f64::consts::PI).abs() < 1e-3, "mu1 = {}", le.mu1);
        let (xi, theta) = le.at_q(0.5, 0.5);
        assert!((theta - xi.sin() / xi).abs() < 1e-6);
    }

    #[test]
    fn lane_emden_n0_matches_analytic() {
        // Uniform density: θ = 1 − ξ²/6, ξ1 = √6, μ1 = ξ1³/3.
        let le = LaneEmden::solve(0.0);
        let xi1 = 6f64.sqrt();
        assert!((le.xi1 - xi1).abs() < 1e-4, "xi1 = {}", le.xi1);
        assert!((le.mu1 - xi1.powi(3) / 3.0).abs() < 1e-3, "mu1 = {}", le.mu1);
        let (xi, theta) = le.at_q(0.125, 0.875);
        assert!((xi - 0.5 * xi1).abs() < 1e-4 && (theta - 0.75).abs() < 1e-4);
    }
}

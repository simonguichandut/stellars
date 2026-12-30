//! Burgers (1969) flow equations as formulated by Thoul, Bahcall & Loeb (1994, ApJ 421, 828).
//!
//! For each species s (ions and electrons), with velocities w_s and residual heat flows r_s:
//!
//!   dp_s/dr + ρ_s g − n_s Z_s e E = Σ_t K_st (w_t − w_s)
//!                                  + Σ_t K_st z_st (m_t r_s − m_s r_t)/(m_s + m_t)
//!
//!   (5/2) n_s k dT/dr = −(5/2) Σ_t K_st z_st m_t/(m_s+m_t) (w_t − w_s) − (2/5) K_ss z''_ss r_s
//!        − Σ_{t≠s} K_st/(m_s+m_t)² (3m_s² + m_t² z'_st + (4/5) m_s m_t z''_st) r_s
//!        + Σ_{t≠s} K_st m_s m_t/(m_s+m_t)² (3 + z'_st − (4/5) z''_st) r_t
//!
//! plus no net mass flow (Σ ρ_s w_s = 0) and no net current (Σ Z_s n_s w_s = 0). The
//! unknowns are w_s, r_s, the electric field E and g (consistent with hydrostatic
//! equilibrium). Resistance coefficients:
//!   K_st = (4/3) √(2π μ_st) (Z_s Z_t e²)² n_s n_t ln Λ_st / (kT)^{3/2},
//! with z = 0.6, z' = 1.3, z'' = 2 (Coulomb collisions), full ionization assumed.

use nalgebra::{DMatrix, DVector};

use super::{ElementDiffusion, InterfaceDiffusion, NION, ion_fractions};
use crate::composition::{A_OTHER, Composition, NSPEC, Species, Z_OTHER};
use crate::constants::*;
use crate::star::PointState;

const M_U: f64 = 1.660_539_07e-24;
const ZZ: f64 = 0.6;
const ZZ1: f64 = 1.3;
const ZZ2: f64 = 2.0;
/// Number of species including electrons.
const NS: usize = NION + 1;
const DIM: usize = 2 * NS + 2;

fn ion_a() -> [f64; NION] {
    let mut a = [A_OTHER; NION];
    for s in Species::ALL {
        a[s.idx()] = s.a();
    }
    a
}

fn ion_z() -> [f64; NION] {
    let mut z = [Z_OTHER; NION];
    for s in Species::ALL {
        z[s.idx()] = s.z();
    }
    z
}

#[derive(Debug, Clone, Copy)]
pub struct Burgers {
    /// Below this temperature (at either point) diffusion is switched off: full
    /// ionization is no longer a reasonable assumption.
    pub t_min: f64,
}

impl Default for Burgers {
    fn default() -> Self {
        Self { t_min: 1.0e5 }
    }
}

/// Solve the Burgers system for one set of local conditions. Returns, for ions,
/// (w0, g) with w_s = w0_s + Σ_t g_st dX_t/dr.
pub fn solve_burgers(
    t: f64,
    rho: f64,
    x: &[f64; NION],
    dlnt_dr: f64,
    dlnrho_dr: f64,
    dlnne_dr: f64,
) -> Option<InterfaceDiffusion> {
    let (a_ion, z_ion) = (ion_a(), ion_z());
    let kt = K_B * t;
    // Species properties: ions then electrons.
    let mut m = [0.0; NS];
    let mut z = [0.0; NS];
    let mut n = [0.0; NS];
    let mut n_e = 0.0;
    for s in 0..NION {
        m[s] = a_ion[s] * M_U;
        z[s] = z_ion[s];
        n[s] = rho * x[s].max(1.0e-20) / m[s];
        n_e += z[s] * n[s];
    }
    m[NION] = M_E;
    z[NION] = -1.0;
    n[NION] = n_e;

    // Coulomb logarithm: screening length = max(Debye length, ion spacing).
    let n_ion: f64 = n[..NION].iter().sum();
    let z2n: f64 = (0..NS).map(|s| z[s] * z[s] * n[s]).sum();
    let lambda_d = (kt / (FOUR_PI * E2 * z2n)).sqrt();
    let a_i = (3.0 / (FOUR_PI * n_ion)).cbrt();
    let lam = lambda_d.max(a_i);

    let mut k = [[0.0; NS]; NS];
    for s in 0..NS {
        for u in 0..NS {
            let mu = m[s] * m[u] / (m[s] + m[u]);
            let zz = (z[s] * z[u]).abs();
            // Iben & MacDonald (1985) effective Coulomb logarithm (Thoul et al. eq. 12).
            let ln_lambda = 0.812_45 * (1.0 + 0.187_69 * (4.0 * kt * lam / (zz * E2)).powf(1.2)).ln();
            k[s][u] = 4.0 / 3.0 * (2.0 * std::f64::consts::PI * mu).sqrt() * (zz * E2).powi(2) * n[s] * n[u]
                * ln_lambda
                / kt.powf(1.5);
        }
    }

    let iw = |s: usize| s;
    let ir = |s: usize| NS + s;
    let (ie, ig) = (2 * NS, 2 * NS + 1);
    let mut mat = DMatrix::<f64>::zeros(DIM, DIM);
    for s in 0..NS {
        // Momentum equation, row s.
        let row = s;
        mat[(row, ig)] = n[s] * m[s] / M_U;
        mat[(row, ie)] = -n[s] * z[s];
        for u in 0..NS {
            if u == s {
                continue;
            }
            let ms = m[s] + m[u];
            mat[(row, iw(u))] -= k[s][u];
            mat[(row, iw(s))] += k[s][u];
            mat[(row, ir(s))] -= k[s][u] * ZZ * m[u] / ms;
            mat[(row, ir(u))] += k[s][u] * ZZ * m[s] / ms;
        }
        // Heat-flow equation, row NS + s.
        let row = NS + s;
        mat[(row, ir(s))] -= 0.4 * k[s][s] * ZZ2;
        for u in 0..NS {
            if u == s {
                continue;
            }
            let ms = m[s] + m[u];
            mat[(row, iw(u))] += 2.5 * k[s][u] * ZZ * m[u] / ms;
            mat[(row, iw(s))] -= 2.5 * k[s][u] * ZZ * m[u] / ms;
            mat[(row, ir(s))] -=
                k[s][u] / (ms * ms) * (3.0 * m[s] * m[s] + m[u] * m[u] * ZZ1 + 0.8 * m[s] * m[u] * ZZ2);
            mat[(row, ir(u))] += k[s][u] * m[s] * m[u] / (ms * ms) * (3.0 + ZZ1 - 0.8 * ZZ2);
        }
        mat[(2 * NS, iw(s))] = n[s] * m[s] / M_U;
        mat[(2 * NS + 1, iw(s))] = n[s] * z[s];
    }

    // Right-hand sides: [structure part, unit dX_t/dr for each ion t].
    let mut rhs = DMatrix::<f64>::zeros(DIM, 1 + NION);
    for s in 0..NS {
        let p_s = n[s] * kt;
        let dlnn = if s < NION { dlnrho_dr } else { dlnne_dr };
        rhs[(s, 0)] = -p_s * (dlnn + dlnt_dr);
        rhs[(NS + s, 0)] = 2.5 * n[s] * kt * dlnt_dr;
    }
    for t in 0..NION {
        rhs[(t, 1 + t)] = -kt * rho / m[t];
    }

    // Equilibrate rows and columns, then LU.
    let mut rs = DVector::<f64>::zeros(DIM);
    for i in 0..DIM {
        let mx = mat.row(i).amax();
        if !(mx > 0.0) {
            return None;
        }
        rs[i] = 1.0 / mx;
    }
    let mut scaled = mat.clone();
    for i in 0..DIM {
        scaled.row_mut(i).scale_mut(rs[i]);
    }
    let mut cs = DVector::<f64>::zeros(DIM);
    for j in 0..DIM {
        let mx = scaled.column(j).amax();
        if !(mx > 0.0) {
            return None;
        }
        cs[j] = 1.0 / mx;
        scaled.column_mut(j).scale_mut(cs[j]);
    }
    for i in 0..DIM {
        rhs.row_mut(i).scale_mut(rs[i]);
    }
    let sol = scaled.lu().solve(&rhs)?;

    let mut out = InterfaceDiffusion { w0: [0.0; NION], g: [[0.0; NION]; NION] };
    for s in 0..NION {
        out.w0[s] = sol[(iw(s), 0)] * cs[iw(s)];
        for t in 0..NION {
            out.g[s][t] = sol[(iw(s), 1 + t)] * cs[iw(s)];
        }
    }
    if out.w0.iter().all(|v| v.is_finite()) { Some(out) } else { None }
}

fn electron_density_per_rho(c: &Composition) -> f64 {
    let x = ion_fractions(c);
    let (a, z) = (ion_a(), ion_z());
    (0..NION).map(|s| x[s] * z[s] / a[s]).sum::<f64>()
}

impl ElementDiffusion for Burgers {
    fn interface(
        &self,
        a: &PointState,
        b: &PointState,
        ca: &Composition,
        cb: &Composition,
    ) -> Option<InterfaceDiffusion> {
        if a.t.min(b.t) < self.t_min {
            return None;
        }
        let dr = b.r - a.r;
        let t = (a.t * b.t).sqrt();
        let rho = (a.rho * b.rho).sqrt();
        let (xa, xb) = (ion_fractions(ca), ion_fractions(cb));
        let x: [f64; NION] = std::array::from_fn(|s| 0.5 * (xa[s] + xb[s]));
        let dlnt = (b.lnt - a.lnt) / dr;
        let dlnrho = (b.rho / a.rho).ln() / dr;
        let dlnne = dlnrho + (electron_density_per_rho(cb) / electron_density_per_rho(ca)).ln() / dr;
        let _ = NSPEC;
        solve_burgers(t, rho, &x, dlnt, dlnrho, dlnne)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{G, MSUN, RSUN};

    /// Solar-centre-like conditions: helium must settle (w < 0), with a velocity of
    /// order 10⁻⁹–10⁻⁸ cm/s, and thermal diffusion must also push helium inward.
    #[test]
    fn helium_settles() {
        let comp = Composition::scaled_solar(0.7, 0.02, 0.0);
        let x = ion_fractions(&comp);
        let (t, rho) = (2.0e6, 0.2);
        let g = G * 0.98 * MSUN / (0.7 * RSUN).powi(2);
        let mu = 0.6;
        let hp = K_B * t / (mu * M_U * g);
        let dlnp = -1.0 / hp;
        let nabla = 0.4;
        let dlnt = nabla * dlnp;
        let d = solve_burgers(t, rho, &x, dlnt, dlnp - dlnt, dlnp - dlnt).unwrap();
        let he4 = Species::He4.idx();
        assert!(d.w0[he4] < 0.0, "w_He = {:e}", d.w0[he4]);
        assert!(d.w0[he4].abs() > 1e-11 && d.w0[he4].abs() < 1e-6, "w_He = {:e}", d.w0[he4]);
        // Pure temperature gradient (at fixed pressure): He moves to hotter regions.
        let d_t = solve_burgers(t, rho, &x, -1e-10, 1e-10, 1e-10).unwrap();
        assert!(d_t.w0[he4] < 0.0, "thermal w_He = {:e}", d_t.w0[he4]);
        // Mass conservation among ions (electrons carry negligible mass).
        let flux: f64 = (0..NION).map(|s| x[s] * d.w0[s]).sum();
        assert!(flux.abs() < 1e-3 * (x[he4] * d.w0[he4]).abs());
    }
}

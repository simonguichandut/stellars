//! Composition update, operator-split from the structure solve: implicit
//! (backward-Euler) burning in each point, then one implicit transport step combining
//! convective mixing, overshoot mixing and microscopic element diffusion.

use nalgebra::{SMatrix, SVector};
use rayon::prelude::*;

use super::{Mesh, Overshoot, Physics, PointState};
use crate::composition::{Composition, NSPEC, Species};
use crate::constants::FOUR_PI;
use crate::diffusion::{InterfaceDiffusion, NION, ion_fractions};
use crate::error::{PhysResult, PhysicsError};
use crate::linalg::BandMatrix;
use crate::nuclear::Network;

/// Burn one point for `dt` at fixed (ρ, T).
pub fn burn(net: &dyn Network, comp: &Composition, rho: f64, t: f64, dt: f64) -> PhysResult<Composition> {
    let y0 = comp.molar();
    let mut y = y0;
    let mut c = *comp;
    for _ in 0..60 {
        c.set_molar(&y);
        let r = net.rates(rho, t, &c);
        let mut jac = SMatrix::<f64, NSPEC, NSPEC>::identity();
        let mut g = SVector::<f64, NSPEC>::zeros();
        for i in 0..NSPEC {
            g[i] = y[i] - y0[i] - dt * r.dydt[i];
            for j in 0..NSPEC {
                jac[(i, j)] -= dt * r.jac[i][j];
            }
        }
        let dy = jac.lu().solve(&(-g)).ok_or(PhysicsError::Singular(0))?;
        let mut max_change = 0.0f64;
        for i in 0..NSPEC {
            let a = Species::ALL[i].a();
            let new = (y[i] + dy[i]).max(0.0);
            max_change = max_change.max(((new - y[i]) * a).abs());
            y[i] = new;
        }
        if max_change < 1.0e-13 {
            c.set_molar(&y);
            return Ok(c);
        }
    }
    Err(PhysicsError::NoConvergence(format!("burn at T={t:.3e}, rho={rho:.3e}")))
}

/// Burn every point in parallel.
pub fn burn_all(net: &dyn Network, comp: &[Composition], st: &[PointState], dt: f64) -> PhysResult<Vec<Composition>> {
    comp.par_iter()
        .zip(st.par_iter())
        .map(|(c, s)| burn(net, c, s.rho, s.t, dt))
        .collect()
}

/// Mixing diffusion coefficient at each point: convective D from MLT, extended by
/// exponential overshoot beyond each convective boundary, and with the radiative
/// layers above the outermost convection zone (the photosphere) mixed into it.
pub fn mixing_profile(st: &[PointState], overshoot: Option<Overshoot>) -> Vec<f64> {
    let n = st.len();
    let mut d: Vec<f64> = st.iter().map(|s| s.d_mix).collect();
    if let Some(ov) = overshoot {
        let base = d.clone();
        for k in 0..n - 1 {
            let (ck, ck1) = (st[k].convective, st[k + 1].convective);
            if ck == ck1 {
                continue;
            }
            // Boundary between k and k+1; `dir` points from the convective into the radiative side.
            let (conv, dir): (usize, isize) = if ck { (k, 1) } else { (k + 1, -1) };
            let f = if dir > 0 { ov.f_above } else { ov.f_below };
            if f <= 0.0 {
                continue;
            }
            let r_b = 0.5 * (st[k].r + st[k + 1].r);
            let hp_b = st[conv].hp.min(st[conv].r.max(r_b));
            // Start point r0, f0 H_P inside the convective zone.
            let r0 = r_b - dir as f64 * ov.f0 * hp_b;
            let mut j = conv as isize;
            while j >= 0 && (j as usize) < n && st[j as usize].convective && (st[j as usize].r - r0) * dir as f64 > 0.0 {
                j -= dir;
            }
            let j0 = (j.clamp(0, n as isize - 1)) as usize;
            let (d0, hp0) = (base[j0].max(base[conv]), st[j0].hp.min(st[j0].r.max(r_b)));
            if d0 <= 0.0 {
                continue;
            }
            let mut i = conv as isize + dir;
            while i >= 0 && (i as usize) < n && !st[i as usize].convective {
                let dist = (st[i as usize].r - r0).abs();
                let dov = d0 * (-2.0 * dist / (f * hp0)).exp();
                if dov < 1.0e-2 {
                    break;
                }
                d[i as usize] = d[i as usize].max(dov);
                i += dir;
            }
        }
    }
    // Radiative photospheric layers above the outer convection zone share its composition.
    if let Some(top) = (0..n).rev().find(|&k| st[k].convective && st[k].t < 1.0e6) {
        let dtop = d[top];
        for dk in d.iter_mut().skip(top + 1) {
            *dk = dk.max(dtop);
        }
    }
    d
}

/// One implicit transport step for all species: mixing (diagonal in species) plus
/// element diffusion (coupling species through the Burgers solution).
pub fn transport(phys: &Physics, mesh: &Mesh, mass: f64, comp: &mut [Composition], st: &[PointState], dt: f64) -> PhysResult<()> {
    let n = comp.len();
    let d_mix = mixing_profile(st, phys.overshoot);
    // Mixing coupling across each interval [g/s].
    let sigma: Vec<f64> = (0..n - 1)
        .map(|k| {
            let d = (d_mix[k] * d_mix[k + 1]).sqrt();
            if d <= 0.0 {
                return 0.0;
            }
            let r = 0.5 * (st[k].r + st[k + 1].r);
            let rho = 0.5 * (st[k].rho + st[k + 1].rho);
            (FOUR_PI * r * r * rho).powi(2) * d / (mesh.dq[k] * mass)
        })
        .collect();
    // Diffusion across intervals not inside a convective zone.
    let diff: Vec<Option<InterfaceDiffusion>> = match &phys.diffusion {
        Some(model) => (0..n - 1)
            .into_par_iter()
            .map(|k| {
                if st[k].convective && st[k + 1].convective {
                    None
                } else {
                    model.interface(&st[k], &st[k + 1], &comp[k], &comp[k + 1])
                }
            })
            .collect(),
        None => vec![None; n - 1],
    };
    if sigma.iter().all(|&s| s == 0.0) && diff.iter().all(Option::is_none) {
        return Ok(());
    }

    let x_old: Vec<[f64; NION]> = comp.iter().map(ion_fractions).collect();
    // Outward mass flux of species s across interval k (between points k and k+1),
    // linear in the new abundances:
    //   F_ks = c0_ks + Σ_t c_kst (X_{k+1,t} − X_{k,t}),   with −σ_k on the diagonal of c.
    // Point k loses dt·F_k, point k+1 gains it.
    let mut c0 = vec![[0.0; NION]; n - 1];
    let mut coef = vec![[[0.0; NION]; NION]; n - 1];
    for k in 0..n - 1 {
        if let Some(dk) = &diff[k] {
            let area = FOUR_PI * (0.5 * (st[k].r + st[k + 1].r)).powi(2);
            let rho = (st[k].rho * st[k + 1].rho).sqrt();
            let dr = st[k + 1].r - st[k].r;
            let xs: [f64; NION] = std::array::from_fn(|s| 0.5 * (x_old[k][s] + x_old[k + 1][s]));
            // Velocities relative to the ion centre of mass, so that Σ_s X_s w_s = 0
            // exactly (Burgers' constraint includes the electrons' tiny mass flux).
            let xsum: f64 = xs.iter().sum();
            let frame = |w: &dyn Fn(usize) -> f64| (0..NION).map(|s| xs[s] * w(s)).sum::<f64>() / xsum;
            let w0_cm = frame(&|s| dk.w0[s]);
            for s in 0..NION {
                c0[k][s] = area * rho * xs[s] * (dk.w0[s] - w0_cm);
            }
            for t in 0..NION {
                let g_cm = frame(&|s| dk.g[s][t]);
                for s in 0..NION {
                    coef[k][s][t] = area * rho * xs[s] * (dk.g[s][t] - g_cm) / dr;
                }
            }
        }
        for s in 0..NION {
            coef[k][s][s] -= sigma[k];
        }
    }

    // Solve for the interface fluxes rather than the abundances. With
    //   X_k = X_old,k + dt (F_{k−1} − F_k)/dm_k,
    // every species' mass is conserved exactly for any F (the update telescopes), even
    // where mixing makes the system extremely stiff (σ dt/dm up to ~10¹⁶). The last
    // species (other metals) carries F_last = −Σ_s F_s, so Σ_s X_s = 1 is kept exactly
    // too; its own flux law is implied, because the fluxes sum to zero (diffusion in the
    // ion centre-of-mass frame, mixing acting equally on all species).
    // Substituting X into the flux law for s < last gives, per interval k,
    //   F_ks − dt Σ_u c'_ksu [F_ku (1/dm_k + 1/dm_{k+1}) − F_{k+1,u}/dm_{k+1} − F_{k−1,u}/dm_k]
    //     = c0_ks + Σ_t c_kst (X_old,{k+1},t − X_old,k,t),     c'_ksu = c_ksu − c_ks,last.
    const NF: usize = NION - 1;
    let last = NION - 1;
    let m = n - 1;
    let idx = |k: usize, s: usize| k * NF + s;
    let dm: Vec<f64> = mesh.w.iter().map(|w| w * mass).collect();
    let mut mat = BandMatrix::new(m * NF, 2 * NF, 2 * NF);
    let mut rhs = vec![0.0; m * NF];
    for k in 0..m {
        for s in 0..NF {
            let row = idx(k, s);
            mat.add(row, row, 1.0);
            let mut b = c0[k][s];
            for t in 0..NION {
                b += coef[k][s][t] * (x_old[k + 1][t] - x_old[k][t]);
            }
            rhs[row] = b;
            for u in 0..NF {
                let c = dt * (coef[k][s][u] - coef[k][s][last]);
                if c == 0.0 {
                    continue;
                }
                mat.add(row, idx(k, u), -c * (1.0 / dm[k] + 1.0 / dm[k + 1]));
                if k + 1 < m {
                    mat.add(row, idx(k + 1, u), c / dm[k + 1]);
                }
                if k > 0 {
                    mat.add(row, idx(k - 1, u), c / dm[k]);
                }
            }
        }
    }
    let f = mat.solve(rhs)?;
    let flux = |k: usize, s: usize| -> f64 {
        if s < last { f[idx(k, s)] } else { -(0..NF).map(|u| f[idx(k, u)]).sum::<f64>() }
    };
    let x: Vec<f64> = (0..n * NION)
        .map(|i| {
            let (k, s) = (i / NION, i % NION);
            let f_in = if k > 0 { flux(k - 1, s) } else { 0.0 };
            let f_out = if k < m { flux(k, s) } else { 0.0 };
            x_old[k][s] + dt * (f_in - f_out) / dm[k]
        })
        .collect();
    let idx = |k: usize, s: usize| k * NION + s;
    for k in 0..n {
        let mut xs: [f64; NION] = std::array::from_fn(|s| x[idx(k, s)].max(0.0));
        let sum: f64 = xs.iter().sum();
        xs.iter_mut().for_each(|v| *v /= sum);
        comp[k].x.copy_from_slice(&xs[..NSPEC]);
        comp[k].x_other = xs[NION - 1];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, OpacityKind};
    use crate::constants::{MSUN, RSUN, YEAR};
    use crate::nuclear::Basic;

    #[test]
    fn burn_matches_rates_and_stays_physical() {
        let c = Composition::scaled_solar(0.7, 0.02, 1e-5);
        let (rho, t) = (100.0, 1.4e7);
        // Short step: forward rate.
        let dt = 1e3 * YEAR;
        let b = burn(&Basic, &c, rho, t, dt).unwrap();
        let rate = Basic.rates(rho, t, &c).dydt[0];
        assert!(((b.hydrogen() - c.hydrogen()) / (rate * dt) - 1.0).abs() < 1e-3);
        // Many long steps: H decreases monotonically to exhaustion, nothing goes
        // negative, and CNO reaches its N-dominated equilibrium on the way.
        let mut b = c;
        for i in 0..400 {
            let next = burn(&Basic, &b, rho, t, 1e9 * YEAR).unwrap();
            assert!(next.hydrogen() <= b.hydrogen());
            assert!(next.x.iter().all(|&x| x >= 0.0));
            assert!((next.x.iter().sum::<f64>() + next.x_other - 1.0).abs() < 1e-14);
            b = next;
            if i == 5 {
                assert!(b.get(Species::N14) > 10.0 * b.get(Species::C12), "CNO not in equilibrium");
            }
        }
        assert!(b.hydrogen() < 1e-2, "X = {}", b.hydrogen());
        // Cold: nothing happens.
        let b = burn(&Basic, &c, 1.0, 5e5, 1e9 * YEAR).unwrap();
        assert!(b.x.iter().zip(&c.x).all(|(a, b)| (a - b).abs() < 1e-15));
    }

    #[test]
    fn convective_mixing_homogenizes_and_conserves() {
        let mut cfg = Config::default();
        cfg.physics.opacity = OpacityKind::Analytic;
        cfg.physics.diffusion = false;
        let phys = Physics::from_config(&cfg).unwrap();
        let n = 40;
        let mesh = Mesh::new(n, 1e-3, 1e-6, 5.0);
        let mass = MSUN;
        let st: Vec<PointState> = (0..n)
            .map(|k| PointState {
                r: RSUN * mesh.q[k].cbrt(),
                rho: 1.0,
                t: 1e7,
                d_mix: 1e12,
                convective: true,
                ..Default::default()
            })
            .collect();
        let mut comp: Vec<Composition> =
            (0..n).map(|k| Composition::scaled_solar(0.3 + 0.4 * mesh.q[k], 0.02, 0.0)).collect();
        let mean_x = |comp: &[Composition]| comp.iter().zip(&mesh.w).map(|(c, w)| c.hydrogen() * w).sum::<f64>();
        let mean = mean_x(&comp);
        // Mixing time R²/D ≈ 10⁹·⁷ s; one implicit step of 10⁹ yr leaves ~10⁻⁷ of the
        // initial gradient.
        transport(&phys, &mesh, mass, &mut comp, &st, 1e9 * YEAR).unwrap();
        assert!((mean_x(&comp) - mean).abs() < 1e-15, "mean X changed by {:e}", mean_x(&comp) - mean);
        for c in &comp {
            assert!((c.hydrogen() - mean).abs() < 1e-7, "X = {} vs {mean}", c.hydrogen());
        }
        // A radiative star (no mixing, no diffusion) is left alone.
        let still: Vec<PointState> = st.iter().map(|s| PointState { d_mix: 0.0, convective: false, ..*s }).collect();
        let before = comp.clone();
        comp[3].x[0] += 0.01;
        comp[3].x[2] -= 0.01;
        let expect = comp[3].x;
        transport(&phys, &mesh, mass, &mut comp, &still, 1e6 * YEAR).unwrap();
        assert_eq!(comp[3].x, expect);
        assert_eq!(comp[5].x, before[5].x);
    }
}

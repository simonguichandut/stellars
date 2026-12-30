//! Adaptive remeshing.
//!
//! A MESA-style mesh function measures, for each interval, how much it exceeds the
//! allowed change in ln P, ln T, ln r, the H and He abundances, and a baseline spacing
//! in the mesh coordinate ξ. Points are then redistributed so that every interval has
//! a mesh-function value ≤ 1 (with a cap on the size ratio of neighbouring intervals).
//! Composition jumps are refined only down to intervals of `min_dq_composition`.
//! The innermost point and the photosphere are kept. The point below the photosphere
//! is kept too, unless the last interval is under-resolved in ln P: then it moves out
//! to the column where Δ ln P to the photosphere equals `max_dlnp` (see
//! [`surface_extension`]), which matters for white dwarfs, whose photospheric column is
//! ~10⁻¹⁶ of their mass. Structure variables are interpolated linearly in
//! z = ln(q/(1−q)); abundances are remapped conservatively.

use super::mesh::logistic;
use super::{Mesh, Star};
use crate::composition::{Composition, Species};
use crate::config::RemeshConfig;
use crate::constants::{FOUR_PI, G};

/// Outward extension of the mesh below the photosphere.
pub struct Extension {
    /// 1 − q of the current outermost interior point and of the new one.
    omq_a: f64,
    omq_b: f64,
    /// Photospheric column expressed as 1 − q: d = P_phot 4πR⁴/(G M²).
    d: f64,
    /// Mesh-function value of the added range.
    c: f64,
}

impl Extension {
    /// Fraction of the way from the old outermost point to the photosphere at 1 − q,
    /// measured in ln(column), with P ≈ P_phot (1 + Σ/Σ_phot) near the surface.
    fn weight(&self, omq: f64) -> f64 {
        ((self.omq_a + self.d) / (omq + self.d)).ln() / ((self.omq_a + self.d) / self.d).ln()
    }
}

/// `Some` when Δ ln P from the outermost interior point to the photosphere exceeds
/// twice `max_dlnp`: the place to move that point to.
pub fn surface_extension(star: &Star, cfg: &RemeshConfig) -> Option<Extension> {
    let n = star.y.len();
    let (a, b) = (&star.y[n - 2], &star.y[n - 1]);
    let dlnp = a[1] - b[1];
    if dlnp <= 2.0 * cfg.max_dlnp {
        return None;
    }
    let (r, p) = (b[0].exp(), b[1].exp());
    let d = p * FOUR_PI * r.powi(4) / (G * star.mass * star.mass);
    let omq_a = logistic(-star.mesh.z[n - 2]);
    let omq_b = d * (cfg.max_dlnp.exp() - 1.0);
    if omq_b >= 0.5 * omq_a {
        return None;
    }
    let ext = Extension { omq_a, omq_b, d, c: 0.0 };
    // The added range, from the old outermost point to the new one, carries the
    // fraction w(omq_b) of the old interval's changes.
    let w = ext.weight(omq_b);
    let c = (dlnp * w / cfg.max_dlnp).max((a[2] - b[2]).abs() * w / cfg.max_dlnt).max(1.0);
    log::debug!("remesh: surface extension from 1 − q = {omq_a:.3e} to {omq_b:.3e} (Δ ln P = {dlnp:.2})");
    Some(Extension { c, ..ext })
}

/// Mesh-function value of each interval 0..n−2 (the last interval, to the photosphere, is fixed).
fn mesh_function(star: &Star, cfg: &RemeshConfig) -> Vec<f64> {
    let n = star.y.len();
    let mesh = &star.mesh;
    (0..n - 2)
        .map(|k| {
            let (a, b) = (&star.y[k], &star.y[k + 1]);
            let (ca, cb) = (&star.comp[k], &star.comp[k + 1]);
            let dx = [Species::H1, Species::He4]
                .iter()
                .map(|&s| (ca.get(s) - cb.get(s)).abs())
                .fold(0.0, f64::max);
            // A composition discontinuity (e.g. at the edge of a convective core) cannot
            // be resolved by splitting: it stays inside one interval after the
            // conservative remap. Cap the composition term so that it never asks for
            // intervals smaller than `min_dq_composition`.
            let dq = mesh.q[k + 1] - mesh.q[k];
            let comp_term = (dx / cfg.max_dx).min(dq / cfg.min_dq_composition);
            [
                (b[0] - a[0]).abs() / cfg.max_dlnr,
                (b[1] - a[1]).abs() / cfg.max_dlnp,
                (b[2] - a[2]).abs() / cfg.max_dlnt,
                comp_term,
                (mesh.xi(k + 1) - mesh.xi(k)) / cfg.max_dxi,
            ]
            .into_iter()
            .fold(0.0, f64::max)
        })
        .collect()
}

/// Largest mesh-function value: > 1 means some interval is under-resolved.
pub fn worst_interval(star: &Star, cfg: &RemeshConfig) -> f64 {
    let ext = surface_extension(star, cfg).map_or(0.0, |e| e.c);
    mesh_function(star, cfg).into_iter().fold(ext, f64::max)
}

/// Build a new mesh and interpolate the model onto it. `star.states` is cleared:
/// it must be recomputed before use.
pub fn remesh(star: &mut Star, cfg: &RemeshConfig) {
    let n = star.y.len();
    let ext = surface_extension(star, cfg);
    let mut c = mesh_function(star, cfg);
    if let Some(e) = &ext {
        c.push(e.c);
    }
    // Limit the growth of interval size: needed resolution spreads to neighbours.
    for k in 1..c.len() {
        c[k] = c[k].max(c[k - 1] / cfg.max_ratio);
    }
    for k in (0..c.len() - 1).rev() {
        c[k] = c[k].max(c[k + 1] / cfg.max_ratio);
    }
    // Cumulative mesh function at old points 0..n−2 (and the new outermost point).
    let np = c.len() + 1;
    let mut s = vec![0.0; np];
    for k in 0..np - 1 {
        s[k + 1] = s[k] + c[k];
    }
    let total = s[np - 1];
    let m = (total.ceil() as usize).max(10);

    // New points: uniform in s; locate each in the old mesh.
    let mut loc = Vec::with_capacity(m + 1);
    let mut k = 0;
    for j in 0..=m {
        let target = total * j as f64 / m as f64;
        while k + 1 < np - 1 && s[k + 1] < target {
            k += 1;
        }
        let f = if j == m { 1.0 } else { ((target - s[k]) / (s[k + 1] - s[k])).clamp(0.0, 1.0) };
        loc.push((k, f));
    }
    let lerp = |a: f64, b: f64, f: f64| a + f * (b - a);
    let old = &star.mesh;
    let z_out = ext.as_ref().map(|e| ((1.0 - e.omq_b) / e.omq_b).ln());
    let z_at = |k: usize| if k < n - 1 { old.z[k] } else { z_out.expect("extension") };
    let mut z: Vec<f64> = loc.iter().map(|&(k, f)| lerp(z_at(k), z_at(k + 1), f)).collect();
    z[0] = old.z[0];
    z[m] = z_at(np - 1);
    // Structure: linear in z, except in the added range, where it follows the column
    // towards the photosphere.
    let y_at = |k: usize, f: f64, zk: f64| -> [f64; 4] {
        match &ext {
            Some(e) if k == n - 2 => {
                let w = e.weight(logistic(-zk));
                std::array::from_fn(|v| lerp(star.y[n - 2][v], star.y[n - 1][v], w))
            }
            _ => std::array::from_fn(|v| lerp(star.y[k][v], star.y[k + 1][v], f)),
        }
    };
    let mut y: Vec<[f64; 4]> = loc.iter().zip(&z).map(|(&(k, f), &zk)| y_at(k, f, zk)).collect();
    y[0] = star.y[0];
    if ext.is_none() {
        y[m] = star.y[n - 2];
    }
    y.push(star.y[n - 1]);
    let new_mesh = Mesh::from_logit(z, old.weight).with_theta(old.theta);

    let comp = remap_composition(old, &star.comp, &new_mesh);
    log::debug!("remesh: {} -> {} points", n, new_mesh.len());
    star.mesh = new_mesh;
    star.y = y;
    star.comp = comp;
    star.states.clear();
}

/// Cell edges (in q) of the mass associated with each point.
fn edges(mesh: &Mesh) -> Vec<f64> {
    let mut e = vec![0.0; mesh.len() + 1];
    for k in 0..mesh.len() {
        e[k + 1] = e[k] + mesh.w[k];
    }
    e
}

/// Conservative (overlap-weighted) remap of point-centred abundances.
fn remap_composition(old: &Mesh, comp: &[Composition], new: &Mesh) -> Vec<Composition> {
    remap_composition_in_mass(old, 1.0, comp, new, 1.0)
}

/// Conservative remap by mass coordinate m (from the centre) from a star of mass
/// `m_old` to one of mass `m_new` ≤ `m_old`: the material above `m_new` is removed.
pub fn remap_composition_in_mass(old: &Mesh, m_old: f64, comp: &[Composition], new: &Mesh, m_new: f64) -> Vec<Composition> {
    let eo: Vec<f64> = edges(old).into_iter().map(|e| e * m_old).collect();
    let en: Vec<f64> = edges(new).into_iter().map(|e| e * m_new).collect();
    let mut out = Vec::with_capacity(new.len());
    let mut i = 0;
    for j in 0..new.len() {
        let (a, b) = (en[j], en[j + 1]);
        while i + 1 < old.len() && eo[i + 1] <= a {
            i += 1;
        }
        let mut acc = Composition { x: [0.0; crate::composition::NSPEC], x_other: 0.0 };
        let mut wsum = 0.0;
        let mut ii = i;
        while ii < old.len() && eo[ii] < b {
            let w = (eo[ii + 1].min(b) - eo[ii].max(a)).max(0.0);
            for (s, x) in acc.x.iter_mut().enumerate() {
                *x += w * comp[ii].x[s];
            }
            acc.x_other += w * comp[ii].x_other;
            wsum += w;
            ii += 1;
        }
        if wsum > 0.0 {
            acc.x.iter_mut().for_each(|x| *x /= wsum);
            acc.x_other /= wsum;
        } else {
            acc = comp[i.min(comp.len() - 1)];
        }
        out.push(acc);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composition::NSPEC;
    use proptest::prelude::*;

    fn mesh_from(mut z: Vec<f64>) -> Mesh {
        z.sort_by(f64::total_cmp);
        z.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        Mesh::from_logit(z, 25.0)
    }

    /// A compact star whose outermost interior point sits at 1 − q = 10⁻⁶, while its
    /// photospheric column is ~10⁻¹⁹ of the mass (a white-dwarf-like surface): one
    /// interval spans Δ ln P ≈ 29. Remeshing must move the outermost point out to the
    /// column where Δ ln P to the photosphere is `max_dlnp`, and resolve the range.
    #[test]
    fn surface_extension_resolves_a_thin_photospheric_column() {
        use crate::constants::{FOUR_PI, G, MSUN};
        let cfg = RemeshConfig::default();
        let (mass, radius, p_phot, t_phot) = (0.5 * MSUN, 1.0e9f64, 1.0e3f64, 2.0e4f64);
        let d = p_phot * FOUR_PI * radius.powi(4) / (G * mass * mass);
        // Interior: P = P_phot (1 + (1 − q)/d), T ∝ P^{1/4}, r and L nearly constant.
        let z: Vec<f64> = (0..120).map(|k| -10.0 + 23.8 * k as f64 / 119.0).collect();
        let mesh = Mesh::from_logit(z.clone(), 25.0);
        let point = |omq: f64| {
            let p = p_phot * (1.0 + omq / d);
            [radius.ln() - 0.01 * omq, p.ln(), (t_phot * (p / p_phot).powf(0.25)).ln(), 1.0]
        };
        let mut y: Vec<[f64; 4]> = z.iter().map(|&zk| point(logistic(-zk))).collect();
        y.push(point(0.0));
        let n = y.len();
        let mut star = Star {
            mesh,
            mass,
            age: 0.0,
            model: 0,
            y,
            comp: vec![Composition::scaled_solar(0.0, 0.02, 0.0); n],
            states: Vec::new(),
        };
        assert!(star.y[n - 2][1] - star.y[n - 1][1] > 20.0);
        assert!(worst_interval(&star, &cfg) > cfg.trigger);
        remesh(&mut star, &cfg);
        let m = star.y.len();
        // The outermost interior point is at 1 − q = d (e^{max_dlnp} − 1), with
        // Δ ln P = max_dlnp to the photosphere.
        let omq = logistic(-star.mesh.z[m - 2]);
        let target = d * (cfg.max_dlnp.exp() - 1.0);
        assert!((omq / target - 1.0).abs() < 1e-6, "1 − q = {omq:e}, target {target:e}");
        let dlnp_last = star.y[m - 2][1] - star.y[m - 1][1];
        assert!((dlnp_last - cfg.max_dlnp).abs() < 1e-3, "Δ ln P = {dlnp_last}");
        // Every interval is resolved: Δ ln P ≤ max_dlnp, to within the error of placing
        // points linearly in z inside each old interval.
        let worst = (0..m - 1).map(|k| star.y[k][1] - star.y[k + 1][1]).fold(0.0, f64::max);
        assert!(worst < 1.1 * cfg.max_dlnp, "largest Δ ln P = {worst}");
        // The photosphere and the structure law are kept.
        assert_eq!(star.y[m - 1], point(0.0));
        for k in 0..m - 1 {
            let expected = point(logistic(-star.mesh.z[k]))[1];
            assert!((star.y[k][1] - expected).abs() < 0.02, "k = {k}: ln P {} vs {}", star.y[k][1], expected);
        }
    }

    proptest! {
        /// The overlap remap conserves the mass of every species exactly (up to
        /// round-off) for arbitrary old and new meshes.
        #[test]
        fn remap_conserves_species(
            z_old in prop::collection::vec(-14.0f64..25.0, 5..80),
            z_new in prop::collection::vec(-14.0f64..25.0, 5..80),
            profile in prop::collection::vec((0.0f64..0.75, 0.0f64..1e-3), 80),
        ) {
            let (old, new) = (mesh_from(z_old), mesh_from(z_new));
            prop_assume!(old.len() > 3 && new.len() > 3);
            let comp: Vec<Composition> = (0..old.len())
                .map(|k| Composition::scaled_solar(profile[k].0, 0.02, profile[k].1))
                .collect();
            let out = remap_composition(&old, &comp, &new);
            for s in 0..NSPEC {
                let before: f64 = comp.iter().zip(&old.w).map(|(c, w)| c.x[s] * w).sum();
                let after: f64 = out.iter().zip(&new.w).map(|(c, w)| c.x[s] * w).sum();
                prop_assert!((after - before).abs() < 1e-14, "species {}: {:e}", s, after - before);
            }
            for c in &out {
                prop_assert!((c.x.iter().sum::<f64>() + c.x_other - 1.0).abs() < 1e-14);
            }
        }
    }
}

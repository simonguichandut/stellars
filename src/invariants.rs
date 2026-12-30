//! Runtime invariant checks, enabled with `numerics.check_invariants` (or
//! `stellars run --check`). Each check returns an error describing the first
//! violation; the evolution loop aborts on it. They are cheap compared with a step,
//! but are off by default.

use thiserror::Error;

use crate::composition::Composition;
use crate::diffusion::{NION, ion_fractions};
use crate::star::{Mesh, PointState};

#[derive(Debug, Error)]
#[error("invariant violated: {0}")]
pub struct Violation(pub String);

pub type CheckResult = Result<(), Violation>;

macro_rules! ensure {
    ($cond:expr, $($fmt:tt)+) => {
        if !$cond {
            return Err(Violation(format!($($fmt)+)));
        }
    };
}

/// Mass fractions are non-negative and sum to one at every point.
pub fn composition_normalized(comp: &[Composition], tol: f64) -> CheckResult {
    for (k, c) in comp.iter().enumerate() {
        let x = ion_fractions(c);
        ensure!(x.iter().all(|&v| v >= 0.0 && v.is_finite()), "negative or non-finite mass fraction at point {k}: {x:?}");
        let sum: f64 = x.iter().sum();
        ensure!((sum - 1.0).abs() <= tol, "mass fractions sum to 1 {:+.3e} at point {k}", sum - 1.0);
    }
    Ok(())
}

/// Total mass of each diffusing ion species [g].
pub fn species_masses(mesh: &Mesh, mass: f64, comp: &[Composition]) -> [f64; NION] {
    let mut m = [0.0; NION];
    for (c, w) in comp.iter().zip(&mesh.w) {
        for (ms, x) in m.iter_mut().zip(ion_fractions(c)) {
            *ms += w * mass * x;
        }
    }
    m
}

/// Species masses are unchanged, relative to the total mass `mass`.
pub fn species_conserved(before: &[f64; NION], after: &[f64; NION], mass: f64, tol: f64, what: &str) -> CheckResult {
    for s in 0..NION {
        let d = (after[s] - before[s]) / mass;
        ensure!(d.abs() <= tol, "{what}: mass of ion {s} changed by {d:+.3e} M (tolerance {tol:.1e})");
    }
    Ok(())
}

/// The mesh weights sum to one and q increases monotonically to 1.
pub fn mesh_consistent(mesh: &Mesh) -> CheckResult {
    let sum: f64 = mesh.w.iter().sum();
    ensure!((sum - 1.0).abs() < 1e-12, "mesh weights sum to 1 {:+.3e}", sum - 1.0);
    ensure!(mesh.q.windows(2).all(|w| w[1] > w[0]), "q is not increasing");
    ensure!(mesh.dq.iter().all(|&d| d > 0.0), "non-positive dq");
    Ok(())
}

/// r increases and P, T decrease outward; ρ > 0 everywhere.
pub fn structure_monotonic(st: &[PointState]) -> CheckResult {
    for k in 0..st.len() - 1 {
        let (a, b) = (&st[k], &st[k + 1]);
        ensure!(b.r > a.r, "r not increasing at point {k}");
        ensure!(b.p < a.p, "P not decreasing at point {k}");
        // T may rise outward where L < 0 (heat flowing inward); otherwise it must
        // decrease, up to round-off between nearly coincident points.
        ensure!(b.t <= a.t * (1.0 + 1e-12) || a.lum < 0.0 || b.lum < 0.0, "T not decreasing at point {k}");
    }
    ensure!(st.iter().all(|s| s.rho > 0.0), "non-positive density");
    Ok(())
}

/// Global energy budget: L_surface = ∫ (ε_nuc + ε_grav) dm, with the same trapezoidal
/// quadrature as the discretized energy equation, so it holds to solver tolerance.
pub fn energy_budget(mesh: &Mesh, mass: f64, st: &[PointState], tol: f64) -> CheckResult {
    let l_int: f64 = st.iter().zip(&mesh.w).map(|(s, w)| s.eps_total() * w * mass).sum();
    let l_surf = st.last().map_or(0.0, |s| s.lum);
    let scale = l_surf.abs().max(st.iter().zip(&mesh.w).map(|(s, w)| (s.eps_nuc * w * mass).abs()).sum());
    let rel = (l_surf - l_int) / scale;
    ensure!(rel.abs() <= tol, "energy budget: L_surf − ∫ε dm = {rel:+.3e} (relative)");
    Ok(())
}

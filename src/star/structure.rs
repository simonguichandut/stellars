//! Henyey-style Newton–Raphson solve of the stellar structure equations.
//!
//! Unknowns per point: (ln r, ln P, ln T, L/L☉). Equations, in order:
//!   - 2 central conditions (series expansion at the innermost point),
//!   - 4 difference equations per interval (mass, hydrostatic, transport, energy),
//!   - 2 surface conditions (from the `Atmosphere`).
//! Each equation couples at most two neighbouring points, so the Jacobian is banded
//! (5 sub- and 5 super-diagonals). It is exact: every point's physics is evaluated
//! with dual numbers carrying the gradient with respect to that point's variables
//! (see `crate::ad`). A finite-difference Jacobian is kept for verification.

use rayon::prelude::*;

use super::{Mesh, OldPoint, Physics, PointAd, PointState};
use crate::ad::{Ad, DualNum, grad};
use crate::atmosphere::SurfaceContext;
use crate::composition::Composition;
use crate::constants::*;
use crate::error::{PhysResult, PhysicsError};
use crate::linalg::BandMatrix;

/// Everything fixed during one structure solve.
pub struct StepContext<'a> {
    pub mesh: &'a Mesh,
    pub mass: f64,
    pub comp: &'a [Composition],
    /// Structure at the start of the step (for ε_grav); `None` for thermal equilibrium.
    pub old: Option<&'a [[f64; 4]]>,
    pub dt: f64,
    /// Change of specific internal energy at the old (P, T) caused by the composition
    /// change since the old structure was computed; enters ε_grav as −Δu/dt.
    pub du_comp: Option<&'a [f64]>,
    /// Convective velocities at the start of the step; when given, convection is
    /// time dependent (see `crate::convection::mlt`).
    pub old_v_conv: Option<&'a [f64]>,
    /// Envelope thermal damping: (minimum effective dt [s], T below which it applies).
    pub envelope_dt: Option<(f64, f64)>,
}

#[derive(Debug, Clone, Copy)]
pub struct NewtonOptions {
    pub max_iter: usize,
    pub tol: f64,
    /// Largest allowed change in any ln variable per iteration.
    pub max_dln: f64,
    /// From this iteration on, a point found radiative stays radiative for the rest of
    /// the solve (MESA's `make_gradr_sticky_in_solver_iters`, which starts after the
    /// third iteration). Stops a convective boundary from creeping one point per
    /// iteration, e.g. at the inner edge of the convective shell of a helium flash.
    pub sticky_radiative_after: Option<usize>,
}

impl Default for NewtonOptions {
    fn default() -> Self {
        Self { max_iter: 40, tol: 1.0e-8, max_dln: 0.5, sticky_radiative_after: None }
    }
}

impl StepContext<'_> {
    fn eval_point(&self, phys: &Physics, k: usize, y: [f64; 4]) -> PhysResult<(PointState, PointAd)> {
        self.eval_point_with(phys, k, y, false)
    }

    fn eval_point_with(
        &self,
        phys: &Physics,
        k: usize,
        y: [f64; 4],
        force_radiative: bool,
    ) -> PhysResult<(PointState, PointAd)> {
        let m = self.mesh.q[k] * self.mass;
        let du_comp = self.du_comp.map_or(0.0, |d| d[k]);
        let v_conv = self.old_v_conv.map(|v| v[k]);
        let old = self.old.map(|o| OldPoint { lnp: o[k][1], lnt: o[k][2], du_comp, v_conv, envelope_dt: self.envelope_dt });
        PointState::evaluate(phys, y, m, &self.comp[k], old, self.dt, force_radiative)
    }

    /// Local physics at every point.
    pub fn eval_all(&self, phys: &Physics, y: &[[f64; 4]]) -> PhysResult<Vec<PointState>> {
        Ok(self.eval_all_ad(phys, y)?.0)
    }

    /// Local physics at every point, with the differentiated quantities.
    pub fn eval_all_ad(&self, phys: &Physics, y: &[[f64; 4]]) -> PhysResult<(Vec<PointState>, Vec<PointAd>)> {
        self.eval_all_ad_with(phys, y, None)
    }

    /// The same, with the points flagged in `radiative` held radiative.
    pub fn eval_all_ad_with(
        &self,
        phys: &Physics,
        y: &[[f64; 4]],
        radiative: Option<&[bool]>,
    ) -> PhysResult<(Vec<PointState>, Vec<PointAd>)> {
        let v: Vec<(PointState, PointAd)> = (0..y.len())
            .into_par_iter()
            .map(|k| self.eval_point_with(phys, k, y[k], radiative.is_some_and(|r| r[k])))
            .collect::<PhysResult<_>>()?;
        Ok(v.into_iter().unzip())
    }

    fn dm(&self, k: usize) -> f64 {
        self.mesh.dq[k] * self.mass
    }
}

fn central(s: &PointAd) -> [Ad; 2] {
    [
        s.lnr - (s.rho.recip() * (3.0 * s.m / FOUR_PI)).ln() / 3.0,
        (s.lum - s.eps * s.m) / LSUN,
    ]
}

fn interval(a: &PointAd, b: &PointAd, dm: f64, theta: f64) -> [Ad; 4] {
    let ra3 = (a.r / b.r).powi(3);
    let vol = (a.rho.recip() + b.rho.recip()) * 0.5;
    let hse = |s: &PointAd| (s.r.powi(4) * s.p).recip() * (G * s.m / FOUR_PI);
    [
        -ra3 + 1.0 - vol * (3.0 * dm / FOUR_PI) / b.r.powi(3),
        b.lnp - a.lnp + (hse(a) + hse(b)) * (0.5 * dm),
        b.lnt - a.lnt - (a.nabla + b.nabla) * (b.lnp - a.lnp) * 0.5,
        (b.lum - a.lum - (a.eps * (1.0 - theta) + b.eps * theta) * dm) / LSUN,
    ]
}

fn surface(ctx: &StepContext, phys: &Physics, p: &PointAd) -> PhysResult<[Ad; 2]> {
    let n = ctx.comp.len();
    let sc = SurfaceContext { eos: phys.eos.as_ref(), opacity: phys.opacity.as_ref(), comp: &ctx.comp[n - 1] };
    phys.atmosphere.residuals(ctx.mass, p, &sc)
}

/// Residuals of all equations, ordered as the rows of the Jacobian.
pub fn residuals(ctx: &StepContext, phys: &Physics, pts: &[PointAd]) -> PhysResult<Vec<f64>> {
    let n = pts.len();
    let mut r = vec![0.0; 4 * n];
    let re = |v: &[Ad]| v.iter().map(|x| x.re).collect::<Vec<_>>();
    r[0..2].copy_from_slice(&re(&central(&pts[0])));
    for k in 0..n - 1 {
        r[2 + 4 * k..6 + 4 * k].copy_from_slice(&re(&interval(&pts[k], &pts[k + 1], ctx.dm(k), ctx.mesh.theta)));
    }
    r[4 * n - 2..].copy_from_slice(&re(&surface(ctx, phys, &pts[n - 1])?));
    Ok(r)
}

/// Residuals and their exact Jacobian. Each interval equation is evaluated twice,
/// with derivatives carried by its left or by its right point.
pub fn linearize(ctx: &StepContext, phys: &Physics, pts: &[PointAd]) -> PhysResult<(Vec<f64>, BandMatrix)> {
    let n = pts.len();
    let frozen: Vec<PointAd> = pts.iter().map(PointAd::frozen).collect();
    let mut res = vec![0.0; 4 * n];
    let mut jac = BandMatrix::new(4 * n, 5, 5);
    let mut put = |rows: usize, col_point: usize, f: &[Ad], res: &mut [f64]| {
        for (e, x) in f.iter().enumerate() {
            res[rows + e] = x.re;
            for (v, d) in grad(x).into_iter().enumerate() {
                jac.set(rows + e, 4 * col_point + v, d);
            }
        }
    };
    put(0, 0, &central(&pts[0]), &mut res);
    for k in 0..n - 1 {
        let row = 2 + 4 * k;
        put(row, k, &interval(&pts[k], &frozen[k + 1], ctx.dm(k), ctx.mesh.theta), &mut res);
        put(row, k + 1, &interval(&frozen[k], &pts[k + 1], ctx.dm(k), ctx.mesh.theta), &mut res);
    }
    put(4 * n - 2, n - 1, &surface(ctx, phys, &pts[n - 1])?, &mut res);
    Ok((res, jac))
}

/// Residual rows that depend on point `j`, with that point replaced by `pj`:
/// (first row, values).
fn local_rows(ctx: &StepContext, phys: &Physics, pts: &[PointAd], j: usize, pj: &PointAd) -> PhysResult<(usize, Vec<f64>)> {
    let n = pts.len();
    let mut rows: Vec<Ad> = Vec::with_capacity(10);
    let first = if j == 0 {
        rows.extend(central(pj));
        0
    } else {
        rows.extend(interval(&pts[j - 1], pj, ctx.dm(j - 1), ctx.mesh.theta));
        4 * j - 2
    };
    if j + 1 < n {
        rows.extend(interval(pj, &pts[j + 1], ctx.dm(j), ctx.mesh.theta));
    } else {
        rows.extend(surface(ctx, phys, pj)?);
    }
    Ok((first, rows.iter().map(|x| x.re).collect()))
}

/// Jacobian by centred finite differences of the residuals (for verification).
pub fn jacobian_fd(ctx: &StepContext, phys: &Physics, y: &[[f64; 4]], rel_step: f64) -> PhysResult<BandMatrix> {
    let n = y.len();
    let (_, pts) = ctx.eval_all_ad(phys, y)?;
    let mut jac = BandMatrix::new(4 * n, 5, 5);
    for j in 0..n {
        for v in 0..4 {
            let h = if v < 3 { rel_step } else { rel_step * y[j][v].abs().max(1.0e-6) };
            let eval = |sign: f64| -> PhysResult<(usize, Vec<f64>)> {
                let mut yp = y[j];
                yp[v] += sign * h;
                let (_, pj) = ctx.eval_point(phys, j, yp)?;
                local_rows(ctx, phys, &pts, j, &pj)
            };
            let (first, rp) = eval(1.0)?;
            let (_, rm) = eval(-1.0)?;
            for (e, (a, b)) in rp.iter().zip(&rm).enumerate() {
                jac.set(first + e, 4 * j + v, (a - b) / (2.0 * h));
            }
        }
    }
    Ok(jac)
}

/// Solve the structure equations, updating `y` in place. Returns the converged point
/// states and the number of Newton iterations.
pub fn solve(
    phys: &Physics,
    ctx: &StepContext,
    y: &mut Vec<[f64; 4]>,
    opts: &NewtonOptions,
) -> PhysResult<(Vec<PointState>, usize)> {
    let n = y.len();
    let (states, mut pts) = ctx.eval_all_ad(phys, y)?;
    let mut sticky = vec![false; n];
    let mut last_states = states;
    for iter in 1..=opts.max_iter {
        if opts.sticky_radiative_after.is_some_and(|i0| iter > i0) {
            for (s, st) in sticky.iter_mut().zip(&last_states) {
                *s |= !st.convective;
            }
        }
        let mask = opts.sticky_radiative_after.map(|_| sticky.as_slice());
        let (res, jac) = linearize(ctx, phys, &pts)?;
        let dx = jac.solve(res.iter().map(|r| -r).collect())?;

        let l_scale = y.iter().map(|v| v[3].abs()).fold(1.0e-3, f64::max);
        let mut max_dln = 0.0f64;
        let mut max_dl = 0.0f64;
        for j in 0..n {
            for v in 0..3 {
                max_dln = max_dln.max(dx[4 * j + v].abs());
            }
            max_dl = max_dl.max(dx[4 * j + 3].abs() / l_scale);
        }
        if !(max_dln.is_finite() && max_dl.is_finite()) {
            return Err(PhysicsError::NonFinite("Newton correction"));
        }
        if log::log_enabled!(log::Level::Trace) {
            diagnose(&res, &dx, n);
        }
        let mut lam = (opts.max_dln / max_dln).min(1.0);

        // Backtrack if the corrected state is outside the domain of the microphysics.
        let mut accepted = None;
        for _ in 0..12 {
            let trial: Vec<[f64; 4]> = (0..n)
                .map(|j| std::array::from_fn(|v| y[j][v] + lam * dx[4 * j + v]))
                .collect();
            match ctx.eval_all_ad_with(phys, &trial, mask) {
                Ok(s) => {
                    accepted = Some((trial, s));
                    break;
                }
                Err(_) => lam *= 0.5,
            }
        }
        let Some((trial, (s, p))) = accepted else {
            return Err(PhysicsError::NoConvergence(format!(
                "no valid Newton step at iteration {iter}"
            )));
        };
        *y = trial;
        pts = p;
        last_states = s.clone();
        log::trace!("  newton {iter}: max dln = {max_dln:.3e}, max dL = {max_dl:.3e}, lambda = {lam:.3}");
        if lam == 1.0 && max_dln < opts.tol && max_dl < opts.tol {
            return Ok((s, iter));
        }
    }
    Err(PhysicsError::NoConvergence(format!("structure: {} iterations", opts.max_iter)))
}

fn diagnose(res: &[f64], dx: &[f64], n: usize) {
    let argmax = |v: &mut dyn Iterator<Item = (usize, f64)>| {
        v.fold((0, 0.0f64), |acc, (i, x)| if x.abs() > acc.1.abs() { (i, x) } else { acc })
    };
    let names = ["mass", "hse", "transport", "energy"];
    let (i, x) = argmax(&mut (0..2).map(|e| (e, res[e])));
    log::trace!("    central res max: eq {i} = {x:.3e}");
    for e in 0..4 {
        let (k, x) = argmax(&mut (0..n - 1).map(|k| (k, res[2 + 4 * k + e])));
        log::trace!("    {:9} res max at interval {k:4}: {x:.3e}", names[e]);
    }
    log::trace!("    surface res: {:.3e} {:.3e}", res[4 * n - 2], res[4 * n - 1]);
    for (v, name) in ["lnr", "lnP", "lnT", "L"].iter().enumerate() {
        let (k, x) = argmax(&mut (0..n).map(|k| (k, dx[4 * k + v])));
        log::trace!("    d{name:3} max at point {k:4}: {x:.3e}");
    }
}

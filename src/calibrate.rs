//! Solar calibration: find α_MLT, initial Y and initial Z such that the model at
//! the target age has the target luminosity, radius and surface Z/X.
//!
//! Newton–Broyden iteration on r(p) = ln(model/target), with the Jacobian from finite
//! differences (perturbed runs in parallel), refreshed whenever a step fails to reduce |r|.

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

use crate::config::Config;
use crate::evolve::{self, RunOptions, RunSummary};

/// Parameter vector: α_MLT, Y, and optionally Z.
fn apply(base: &Config, p: &[f64]) -> Config {
    let mut c = base.clone();
    c.physics.alpha_mlt = p[0];
    c.star.y = p[1];
    if p.len() > 2 {
        c.star.z = p[2];
    }
    c
}

fn residual(cfg: &Config, s: &RunSummary, n: usize) -> DVector<f64> {
    let cal = &cfg.calibration;
    let mut r = vec![(s.l_lsun / cal.target_l_lsun).ln(), (s.r_rsun / cal.target_r_rsun).ln()];
    if n > 2 {
        r.push((s.zx_surf / cal.target_zx).ln());
    }
    DVector::from_vec(r)
}

fn evaluate(base: &Config, p: &[f64]) -> anyhow::Result<(RunSummary, DVector<f64>)> {
    let cfg = apply(base, p);
    let s = evolve::run(&cfg, RunOptions { write_output: false, verbose: false })?;
    let r = residual(base, &s, p.len());
    Ok((s, r))
}

fn jacobian(base: &Config, p: &[f64], r0: &DVector<f64>, h: &[f64]) -> anyhow::Result<DMatrix<f64>> {
    let n = p.len();
    let cols: Vec<DVector<f64>> = (0..n)
        .into_par_iter()
        .map(|j| {
            let mut pj = p.to_vec();
            pj[j] += h[j];
            evaluate(base, &pj).map(|(_, r)| (r - r0) / h[j])
        })
        .collect::<anyhow::Result<_>>()?;
    Ok(DMatrix::from_columns(&cols))
}

pub fn run(base: &Config) -> anyhow::Result<()> {
    let fit_z = base.calibration.target_zx > 0.0;
    let mut p = vec![base.physics.alpha_mlt, base.star.y];
    let mut h = vec![0.05, 0.004];
    let max_step = [0.3, 0.02, 0.002];
    if fit_z {
        p.push(base.star.z);
        h.push(0.0005);
    }
    let n = p.len();
    let names = ["alpha", "Y", "Z"];
    let tol = base.calibration.tol;

    let (mut s, mut r) = evaluate(base, &p)?;
    let report = |it: usize, p: &[f64], s: &RunSummary, r: &DVector<f64>| {
        let pars: Vec<String> = p.iter().zip(names).map(|(v, k)| format!("{k}={v:.5}")).collect();
        log::info!(
            "calib {it:2}: {}  ->  L={:.5} R={:.5} (Z/X)s={:.5} Ys={:.4} r_cz={:.3}  |r|={:.2e}  ({} models)",
            pars.join(" "),
            s.l_lsun,
            s.r_rsun,
            s.zx_surf,
            s.y_surf,
            s.r_cz_base,
            r.amax(),
            s.models
        );
    };
    report(0, &p, &s, &r);
    let mut jac = jacobian(base, &p, &r, &h)?;
    for it in 1..=base.calibration.max_iter {
        if r.amax() < tol {
            break;
        }
        let dp = jac.clone().lu().solve(&(-&r)).ok_or_else(|| anyhow::anyhow!("singular calibration Jacobian"))?;
        // Limit the step size per parameter.
        let scale = (0..n).map(|j| (dp[j].abs() / max_step[j]).max(1.0)).fold(1.0, f64::max);
        let dp = dp / scale;
        let p_new: Vec<f64> = (0..n).map(|j| p[j] + dp[j]).collect();
        let (s_new, r_new) = evaluate(base, &p_new)?;
        report(it, &p_new, &s_new, &r_new);
        if r_new.norm() < r.norm() {
            // Broyden rank-1 update.
            let df = &r_new - &r;
            let denom = dp.dot(&dp);
            jac += (df - &jac * &dp) * dp.transpose() / denom;
            p = p_new;
            s = s_new;
            r = r_new;
        } else {
            // Poor step: rebuild the Jacobian at the new point and continue from the better one.
            log::info!("calib: step did not improve; recomputing Jacobian");
            let (pb, rb) = if r_new.norm() < r.norm() { (p_new, r_new) } else { (p.clone(), r.clone()) };
            p = pb;
            r = rb;
            jac = jacobian(base, &p, &r, &h)?;
        }
    }
    let _ = s;
    anyhow::ensure!(r.amax() < tol * 10.0, "calibration did not converge (|r| = {:.2e})", r.amax());

    let cfg = apply(base, &p);
    std::fs::create_dir_all(&cfg.output.dir)?;
    let path = cfg.output.dir.join("calibrated.toml");
    cfg.save(&path)?;
    log::info!("calibrated parameters written to {}; running final model with output", path.display());
    let s = evolve::run(&cfg, RunOptions { write_output: true, verbose: false })?;
    log::info!(
        "calibrated model: alpha={:.4} Y={:.4} Z={:.5} -> L={:.4} R={:.4} Teff={:.0} (Z/X)s={:.4} Ys={:.4} r_cz={:.3} R",
        cfg.physics.alpha_mlt,
        cfg.star.y,
        cfg.star.z,
        s.l_lsun,
        s.r_rsun,
        s.teff,
        s.zx_surf,
        s.y_surf,
        s.r_cz_base
    );
    Ok(())
}

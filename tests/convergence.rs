//! Resolution and timestep convergence of the solar model at 4.57 Gyr.
//! Slow (three full runs): `cargo test --release -- --ignored`.

mod common;

use stellars::config::Config;
use stellars::evolve::{RunOptions, RunSummary, run};

fn solar(f: impl FnOnce(&mut Config)) -> RunSummary {
    let mut cfg = Config::load(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/inlists/sun.toml"))).unwrap();
    f(&mut cfg);
    run(&cfg, RunOptions { write_output: false, verbose: false }).unwrap()
}

fn report(name: &str, base: &RunSummary, s: &RunSummary) -> [f64; 3] {
    let d = [s.l_lsun / base.l_lsun - 1.0, s.r_rsun / base.r_rsun - 1.0, s.y_surf - base.y_surf];
    println!("{name:10}: dL/L = {:+.2e}, dR/R = {:+.2e}, dYs = {:+.2e} ({} models)", d[0], d[1], d[2], s.models);
    d
}

#[test]
#[ignore = "slow: three full solar runs"]
fn solar_model_is_converged() {
    let base = solar(|_| {});
    let fine_mesh = solar(|c| {
        c.numerics.n_zones *= 2;
        let r = &mut c.numerics.remesh;
        for v in [&mut r.max_dlnp, &mut r.max_dlnt, &mut r.max_dlnr, &mut r.max_dx, &mut r.max_dxi] {
            *v *= 0.5;
        }
    });
    let fine_dt = solar(|c| {
        let n = &mut c.numerics;
        for v in [&mut n.dt_max_yr, &mut n.max_dx, &mut n.max_dx_burn, &mut n.max_dlogt_center, &mut n.max_dlogrho_center, &mut n.max_dlogl, &mut n.max_dlogteff, &mut n.max_dlogl_he] {
            *v *= 0.5;
        }
    });
    for d in [report("mesh / 2", &base, &fine_mesh), report("dt / 2", &base, &fine_dt)] {
        assert!(d[0].abs() < 2e-3 && d[1].abs() < 1e-3 && d[2].abs() < 1e-3, "not converged: {d:?}");
    }
}

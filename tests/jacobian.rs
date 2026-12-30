//! The autodiff Henyey Jacobian agrees with finite differences of the residuals.

use stellars::config::{AtmosphereKind, Config};
use stellars::star::structure::{StepContext, jacobian_fd, linearize};
use stellars::star::{Physics, initial};

#[test]
fn autodiff_jacobian_matches_finite_differences() {
    for atmosphere in [AtmosphereKind::Simple, AtmosphereKind::GreyIntegrated] {
        let mut cfg = Config::default();
        cfg.numerics.n_zones = 200;
        cfg.physics.atmosphere = atmosphere;
        cfg.physics.eos_debye_huckel = true;
        println!("{atmosphere:?}");
        check(&cfg);
    }
}

fn check(cfg: &Config) {
    let phys = Physics::from_config(cfg).unwrap();
    let star = initial::polytrope(cfg, &phys);
    let old: Vec<[f64; 4]> = star.y.iter().map(|y| [y[0], y[1] + 1e-3, y[2] - 1e-3, y[3]]).collect();
    let ctx = StepContext { mesh: &star.mesh, mass: star.mass, comp: &star.comp, old: Some(&old), dt: 3.0e13, du_comp: None, old_v_conv: None, envelope_dt: None };
    let (_, pts) = ctx.eval_all_ad(&phys, &star.y).unwrap();
    let (_, jac) = linearize(&ctx, &phys, &pts).unwrap();
    let fd = jacobian_fd(&ctx, &phys, &star.y, 1e-6).unwrap();

    let n = star.y.len();
    let mut worst = [[(0.0f64, 0usize); 4]; 10];
    for row in 0..4 * n {
        let kind = if row < 2 { row } else if row >= 4 * n - 2 { 8 + row - (4 * n - 2) } else { 2 + (row - 2) % 4 };
        let lo = row.saturating_sub(5);
        let hi = (row + 6).min(4 * n);
        let scale = (lo..hi).map(|c| fd.get(row, c).abs()).fold(1e-300, f64::max);
        for col in lo..hi {
            let (a, f) = (jac.get(row, col), fd.get(row, col));
            let err = (a - f).abs() / scale;
            let v = col % 4;
            if err > worst[kind][v].0 {
                worst[kind][v] = (err, row);
            }
        }
    }
    let names = ["center0", "center1", "mass", "hse", "transport", "energy", "-", "-", "surf0", "surf1"];
    let mut bad = false;
    for (k, w) in worst.iter().enumerate() {
        if k == 6 || k == 7 {
            continue;
        }
        println!("{:10} {:?}", names[k], w);
        bad |= w.iter().any(|(e, _)| *e > 1e-7);
    }
    assert!(!bad, "autodiff and finite-difference Jacobians disagree");
}

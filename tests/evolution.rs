//! Evolution with all runtime invariant checks enabled.

mod common;

use stellars::evolve::{RunOptions, run};

#[test]
fn first_gyr_with_invariant_checks() {
    let mut cfg = common::solar_config();
    cfg.numerics.max_age_yr = 1.0e9;
    cfg.numerics.check_invariants = true;
    let s = run(&cfg, RunOptions { write_output: false, verbose: false }).unwrap();
    assert!((s.age_yr - 1.0e9).abs() < 1.0);
    // The Sun brightens on the main sequence; diffusion depletes surface helium.
    assert!((0.75..0.80).contains(&s.l_lsun), "L = {}", s.l_lsun);
    assert!(s.y_surf < cfg.star.y - 0.002, "Ys = {}", s.y_surf);
}

#[test]
fn saved_model_round_trips() {
    use stellars::star::structure::StepContext;
    let cfg = common::solar_config();
    let (phys, star) = common::zams(&cfg);
    let dir = std::env::temp_dir().join(format!("stellars-model-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("zams.model.json");
    star.save(&path).unwrap();
    let mut loaded = stellars::star::Star::load(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(loaded.y, star.y);
    assert_eq!(loaded.mesh.q, star.mesh.q);
    assert!(loaded.comp.iter().zip(&star.comp).all(|(a, b)| a.x == b.x && a.x_other == b.x_other));
    let ctx = StepContext { mesh: &loaded.mesh, mass: loaded.mass, comp: &loaded.comp, old: None, dt: 0.0, du_comp: None, old_v_conv: None, envelope_dt: None };
    loaded.states = ctx.eval_all(&phys, &loaded.y).unwrap();
    assert_eq!(loaded.luminosity(), star.luminosity());
    assert_eq!(loaded.center().rho, star.center().rho);
}

//! The metal-rich 1.3 Msun star of `inlists/1.3M_ms_high_Z.toml` (Z = 0.04, Y = 0.32).

use stellars::config::Config;
use stellars::evolve::{RunOptions, run};

fn config() -> Config {
    Config::load(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/inlists/1.3M_ms_high_Z.toml"))).unwrap()
}

#[test]
fn main_sequence_with_invariant_checks() {
    // First Gyr: CNO burning in a convective core whose boundary moves through the
    // hydrogen profile it leaves behind (the case that stresses mixing, remeshing
    // and timestep control).
    let mut cfg = config();
    cfg.numerics.max_age_yr = 1.0e9;
    cfg.numerics.check_invariants = true;
    let s = run(&cfg, RunOptions { write_output: false, verbose: false }).unwrap();
    assert_eq!(s.stop_reason, "max_age_yr");
    assert!((2.2..2.5).contains(&s.l_lsun), "L = {}", s.l_lsun);
    // CN-cycle equilibrium leaves ¹⁴N ≈ 0.012 as catalyst (¹⁶O hardly burns), close to
    // the solar total CNO, so at T_c ≈ 1.8×10⁷ K pp and CNO are comparable at the
    // centre and CNO gives a modest share of L, enough for a convective core.
    let f_cno = s.l_cno_lsun / (s.l_cno_lsun + s.l_pp_lsun);
    assert!((0.08..0.3).contains(&f_cno), "L_CNO/L_nuc = {f_cno}");
    assert!((0.04..0.12).contains(&s.m_conv_core_msun), "M_cc = {}", s.m_conv_core_msun);
    assert!((0.45..0.6).contains(&s.x_center), "Xc = {}", s.x_center);
}

#[test]
#[ignore = "slow: full run to log L = 0.7 (~40 s)"]
fn evolves_past_core_hydrogen_exhaustion() {
    let mut cfg = config();
    cfg.numerics.check_invariants = true;
    let s = run(&cfg, RunOptions { write_output: false, verbose: false }).unwrap();
    assert!(s.stop_reason.starts_with("log L"), "stopped on {}", s.stop_reason);
    assert!(s.x_center < 1e-6, "Xc = {}", s.x_center);
    // A subgiant: cooler and larger, with a deep convective envelope.
    assert!((4500.0..5300.0).contains(&s.teff), "Teff = {}", s.teff);
    assert!(s.r_cz_base < 0.5, "r_cz = {}", s.r_cz_base);
}

//! Properties of the relaxed zero-age main-sequence Sun.

mod common;

use stellars::constants::*;
use stellars::invariants;

#[test]
fn zams_sun_is_in_equilibrium() {
    let cfg = common::solar_config();
    let (_, star) = common::zams(&cfg);
    let st = &star.states;
    let mass = star.mass;

    // Thermal equilibrium: nuclear luminosity balances the surface luminosity.
    let l_nuc = star.integrate(|s| s.eps_nuc);
    assert!((l_nuc / star.luminosity() - 1.0).abs() < 1e-3, "L_nuc/L = {}", l_nuc / star.luminosity());
    invariants::energy_budget(&star.mesh, mass, st, 1e-8).unwrap();
    invariants::structure_monotonic(st).unwrap();
    invariants::mesh_consistent(&star.mesh).unwrap();

    // Virial theorem for hydrostatic equilibrium: ∫ 3P/ρ dm = ∫ Gm/r dm (+ a negligible
    // surface-pressure term).
    let thermal = star.integrate(|s| 3.0 * s.p / s.rho);
    let grav = star.integrate(|s| if s.r > 0.0 { G * s.m / s.r } else { 0.0 });
    assert!((thermal / grav - 1.0).abs() < 2e-3, "virial ratio = {}", thermal / grav);

    // Standard ZAMS Sun (e.g. MESA, Bahcall et al.): L ≈ 0.7 L☉, R ≈ 0.88 R☉,
    // T_c ≈ 1.35–1.45×10⁷ K, outer convection zone down to ≈ 0.7 R.
    let (l, r) = (star.luminosity() / LSUN, star.radius() / RSUN);
    assert!((0.68..0.78).contains(&l), "L = {l}");
    assert!((0.85..0.90).contains(&r), "R = {r}");
    assert!((1.33e7..1.47e7).contains(&star.center().t), "Tc = {:e}", star.center().t);
    let top = st.iter().rposition(|s| s.convective).expect("no convective envelope");
    let base_k = (0..top).rev().find(|&k| !st[k].convective).unwrap() + 1;
    let base = st[base_k].r / star.radius();
    assert!((0.65..0.78).contains(&base), "base of convective envelope at {base} R");
}

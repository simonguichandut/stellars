//! Cold white dwarfs: hydrostatic spheres of degenerate matter built with the full EOS,
//! compared with Chandrasekhar's T = 0 theory.
//!
//! The spheres are integrated outward in ln P (RK4, from a central series expansion)
//! at a fixed low temperature. The reference uses the analytic T = 0 pressure of a
//! relativistic electron gas with the same μ_e plus the electrostatic pressure of the
//! ions in the uniform electron background, P_C = n_i kT u(Γ)/3, Γ = Z² e²/(a_i kT)
//! ≫ 1, with the Chabrier & Potekhin (1998) fit (u ≈ −0.905 Γ, Salpeter's Madelung
//! energy), so the comparison isolates the rest of the EOS: thermal electron and ion
//! pressure, ionization, and the Fermi–Dirac quadrature at η up to ~10⁶.

use std::f64::consts::PI;

use stellars::composition::{Composition, NSPEC, Species};
use stellars::constants::{C_LIGHT, E2, G, H_PLANCK, K_B, M_E, MSUN, N_A};
use stellars::eos::{Eos, MetalIonization, SahaEos};

/// Temperature of the "cold" models [K]: low enough that thermal pressure is a small
/// correction where most of the mass sits.
const T_COLD: f64 = 3.0e5;

/// μ_e with the atomic masses the EOS uses for the mass density (the network's
/// `Composition::ye` uses integer mass numbers).
fn mu_e(s: Species) -> f64 {
    match s {
        Species::He4 => 4.002_602 / 2.0,
        Species::C12 => 2.0,
        Species::O16 => 15.994_915 / 8.0,
        _ => unimplemented!(),
    }
}

fn pure(s: Species) -> Composition {
    let mut c = Composition::scaled_solar(0.0, 0.0, 0.0);
    c.x = [0.0; NSPEC];
    c.x[s as usize] = 1.0;
    c.x_other = 0.0;
    c
}

/// Chandrasekhar's T = 0 electron gas: P(x) and ρ(x), x = p_F/(m_e c); with ions of
/// charge z (0: none) adding their T = 0 Coulomb pressure.
struct Chandrasekhar {
    mu_e: f64,
    z: f64,
}

impl Chandrasekhar {
    fn a() -> f64 {
        PI * M_E.powi(4) * C_LIGHT.powi(5) / (3.0 * H_PLANCK.powi(3))
    }
    /// P(x) = A [x(2x² − 3)√(1 + x²) + 3 asinh x]. For small x the closed form
    /// cancels catastrophically; use the series of P = 8A ∫ x⁴ (1 + x²)^{−1/2} dx.
    /// Total pressure. At T = 0 the Madelung term overwhelms the electrons near
    /// ρ ~ 1 g cm⁻³ (where real matter is not cold): it is limited there,
    /// P_C → P_C P_e²/(P_e² + 4P_C²), which keeps P > 3P_e/4 in layers of negligible
    /// mass and changes P_C by < 0.1% where |P_C| < 0.015 P_e.
    fn p(&self, x: f64) -> f64 {
        let (pe, pc) = (self.p_e(x), self.p_coulomb(x));
        pe + pc * pe * pe / (pe * pe + 4.0 * pc * pc)
    }
    /// Ion-plasma Coulomb pressure n_i kT u(Γ)/3 at T_COLD.
    fn p_coulomb(&self, x: f64) -> f64 {
        if self.z == 0.0 {
            return 0.0;
        }
        let n_e = 8.0 * PI / 3.0 * (M_E * C_LIGHT / H_PLANCK).powi(3) * x.powi(3);
        let n_i = n_e / self.z;
        let a_i = (3.0 / (4.0 * PI * n_i)).cbrt();
        let kt = K_B * T_COLD;
        let gamma = self.z * self.z * E2 / (a_i * kt);
        let (a1, a2) = (-0.9052f64, 0.6322f64);
        let a3 = -(3.0f64.sqrt()) / 2.0 - a1 / a2.sqrt();
        let u = gamma.powf(1.5) * (a1 / (gamma + a2).sqrt() + a3 / (gamma + 1.0));
        n_i * kt * u / 3.0
    }
    fn p_e(&self, x: f64) -> f64 {
        if x < 0.1 {
            let (mut b, mut sum) = (1.0, 0.0);
            for k in 0..12 {
                sum += b * x.powi(5 + 2 * k) / (5 + 2 * k) as f64;
                b *= -(2 * k + 1) as f64 / (2 * k + 2) as f64;
            }
            8.0 * Self::a() * sum
        } else {
            let s = (1.0 + x * x).sqrt();
            Self::a() * (x * (2.0 * x * x - 3.0) * s + 3.0 * x.asinh())
        }
    }
    fn dp_dx(&self, x: f64) -> f64 {
        let h = 1e-6;
        (self.p(x * (1.0 + h)) - self.p(x * (1.0 - h))) / (2.0 * h * x)
    }
    fn rho(&self, x: f64) -> f64 {
        let n_e = 8.0 * PI / 3.0 * (M_E * C_LIGHT / H_PLANCK).powi(3) * x.powi(3);
        self.mu_e * n_e / N_A
    }
    /// x such that P(x) = p (Newton in ln x).
    fn x_of_p(&self, p: f64) -> f64 {
        // Start from the better of the two polytropic limits.
        let x_nr = (p / (1.6 * Self::a())).powf(0.2);
        let x_ur = (p / (2.0 * Self::a())).powf(0.25);
        let mut x = if x_nr < 1.0 { x_nr } else { x_ur };
        for _ in 0..60 {
            let step = -(self.p(x).ln() - p.ln()) / (self.dp_dx(x) * x / self.p(x));
            x *= step.clamp(-1.0, 1.0).exp();
            if step.abs() < 1e-14 {
                break;
            }
        }
        x
    }
}

struct Sphere {
    mass: f64,
    radius: f64,
}

/// Integrate dr/d ln P = −P r²/(G m ρ), dm/d ln P = 4π r² ρ dr/d ln P from the centre
/// (ln P = ln_pc) to ln P = ln_pc − depth. The independent variable is
/// u = ln(ln P_c − ln P), which concentrates steps near the centre, where r ∝ (ΔP)^{1/2}.
fn integrate(rho_of: &dyn Fn(f64) -> f64, ln_pc: f64, depth: f64, steps: usize) -> Sphere {
    let rho_c = rho_of(ln_pc);
    let pc = ln_pc.exp();
    // Central series: start where P has dropped by a fraction ε.
    let eps = 1e-8;
    let r0 = (eps * pc / (2.0 * PI / 3.0 * G * rho_c * rho_c)).sqrt();
    let m0 = 4.0 * PI / 3.0 * rho_c * r0.powi(3);
    let (u0, u1) = ((-(1.0 - eps).ln()).ln(), depth.ln());
    let rhs = |u: f64, y: [f64; 2]| {
        let s = ln_pc - u.exp();
        let rho = rho_of(s);
        let drds = -s.exp() * y[0] * y[0] / (G * y[1] * rho);
        let dsdu = -u.exp();
        [drds * dsdu, 4.0 * PI * y[0] * y[0] * rho * drds * dsdu]
    };
    let h = (u1 - u0) / steps as f64;
    let (mut u, mut y) = (u0, [r0, m0]);
    for _ in 0..steps {
        let k1 = rhs(u, y);
        let k2 = rhs(u + h / 2.0, [y[0] + h / 2.0 * k1[0], y[1] + h / 2.0 * k1[1]]);
        let k3 = rhs(u + h / 2.0, [y[0] + h / 2.0 * k2[0], y[1] + h / 2.0 * k2[1]]);
        let k4 = rhs(u + h, [y[0] + h * k3[0], y[1] + h * k3[1]]);
        for i in 0..2 {
            y[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        u += h;
    }
    Sphere { mass: y[1], radius: y[0] }
}

/// Central pressure of the full EOS at density ρ_c (secant on ln P).
fn ln_pc_for(eos: &SahaEos, comp: &Composition, rho_c: f64, guess: f64) -> f64 {
    let f = |lp: f64| eos.state(lp, T_COLD.ln(), comp).unwrap().rho.ln() - rho_c.ln();
    let (mut a, mut b) = (guess, guess + 0.01);
    let (mut fa, mut fb) = (f(a), f(b));
    for _ in 0..50 {
        let c = b - fb * (b - a) / (fb - fa);
        (a, fa, b) = (b, fb, c);
        fb = f(b);
        if fb.abs() < 1e-12 {
            break;
        }
    }
    b
}

fn eos() -> SahaEos {
    SahaEos { metals: MetalIonization::Saha, debye_huckel: true }
}

/// Both models at central density ρ_c, integrated to P = 10^{−decades} P_c.
fn models(species: Species, rho_c: f64, decades: f64) -> (Sphere, Sphere) {
    let comp = &pure(species);
    let e = eos();
    let z = match species {
        Species::He4 => 2.0,
        Species::C12 => 6.0,
        _ => 8.0,
    };
    let reference = Chandrasekhar { mu_e: mu_e(species), z };
    let ln_pc0 = reference.p((rho_c / reference.rho(1.0)).cbrt()).ln();
    let ln_pc = ln_pc_for(&e, comp, rho_c, ln_pc0);
    let depth = decades * std::f64::consts::LN_10;
    let ours = integrate(&|lp| e.state(lp, T_COLD.ln(), comp).unwrap().rho, ln_pc, depth, 1200);
    let cold = integrate(&|lp| reference.rho(reference.x_of_p(lp.exp())), ln_pc0, depth, 1200);
    (ours, cold)
}

#[test]
fn reference_integrator_reproduces_polytropic_limits() {
    // Non-relativistic limit: n = 3/2 polytrope, P = K ρ^{5/3}.
    let mu_e = 2.0;
    let reference = Chandrasekhar { mu_e, z: 0.0 };
    let k = (3.0 / PI).powf(2.0 / 3.0) * H_PLANCK.powi(2) / (20.0 * M_E * (mu_e / N_A).powf(5.0 / 3.0));
    let rho_c = 1.0e2;
    let x_c = (rho_c / reference.rho(1.0)).cbrt();
    let s = integrate(&|lp| reference.rho(reference.x_of_p(lp.exp())), reference.p(x_c).ln(), 23.0, 1200);
    let (xi1, m1) = (3.653_75, 2.714_06);
    let a = (2.5 * k * rho_c.powf(-1.0 / 3.0) / (4.0 * PI * G)).sqrt();
    let (r_le, m_le) = (a * xi1, 4.0 * PI * a.powi(3) * rho_c * m1);
    // Relativistic correction at x_c ≈ 0.04 is O(x²) ~ 10⁻³.
    assert!((s.radius / r_le - 1.0).abs() < 3e-3, "R/R_LE = {}", s.radius / r_le);
    assert!((s.mass / m_le - 1.0).abs() < 3e-3, "M/M_LE = {}", s.mass / m_le);

    // Ultra-relativistic limit: M → M_Ch = (√(3π)/2) 2.01824 (ħc/G)^{3/2} / (μ_e m_u)².
    let hbar_c = H_PLANCK * C_LIGHT / (2.0 * PI);
    let m_ch = (3.0 * PI).sqrt() / 2.0 * 2.018_24 * (hbar_c / G).powf(1.5) / (mu_e / N_A).powi(2);
    assert!((m_ch / MSUN - 1.4567).abs() < 2e-3, "M_Ch = {}", m_ch / MSUN);
    let mut last = 0.0;
    for log_rho in [8.0, 9.0, 10.0, 11.0, 12.0] {
        let x_c = (10f64.powf(log_rho) / reference.rho(1.0)).cbrt();
        let s = integrate(&|lp| reference.rho(reference.x_of_p(lp.exp())), reference.p(x_c).ln(), 30.0, 2000);
        assert!(s.mass > last && s.mass < m_ch, "M({log_rho}) = {}", s.mass / MSUN);
        last = s.mass;
    }
    assert!(last / m_ch > 0.98, "M(10¹²)/M_Ch = {}", last / m_ch);
}

#[test]
fn helium_carbon_and_oxygen_white_dwarfs_match_chandrasekhar() {
    // Masses from integrations to P = 10⁻¹⁰ P_c. Radii are compared inside the
    // degenerate interior (P = 10⁻⁴ P_c for He): at T = 3×10⁵ K low-mass dwarfs have
    // non-degenerate envelopes many scale heights thick, which add ~10% to the
    // photospheric radius at M ≈ 0.05 M☉ (a real thermal effect, absent at T = 0).
    // Remaining differences: ion and electron thermal pressure, O(n_i kT/P_e) ≲ 10⁻².
    for (name, sp) in [("He", Species::He4), ("C", Species::C12), ("O", Species::O16)] {
        // The K shell of C and O is bound at 3×10⁵ K below ρ ~ 10⁴–10⁵ g cm⁻³ (orbits
        // smaller than the ion spacing), which lowers P there through μ_e = 3. For them
        // the radius is compared deeper, and from higher central densities.
        let (first, decades_r) = if sp == Species::He4 { (4.0, 4.0) } else { (6.0, 2.0) };
        let mut log_rho = first;
        while log_rho <= 10.0 {
            let rho_c = 10f64.powf(log_rho);
            let (ours, cold) = models(sp, rho_c, 10.0);
            let dm = ours.mass / cold.mass - 1.0;
            let (ours_r, cold_r) = models(sp, rho_c, decades_r);
            let dr = ours_r.radius / cold_r.radius - 1.0;
            eprintln!(
                "{name} log rho_c = {log_rho}: M = {:.4} Msun (dM/M = {dm:+.2e}), R(1e-{decades_r} Pc) = {:.4e} cm (dR/R = {dr:+.2e}), R(1e-10 Pc)/R_cold = {:.4}",
                ours.mass / MSUN,
                ours_r.radius,
                ours.radius / cold.radius
            );
            // Thermal corrections scale as kT/E_F ∝ ρ^{−2/3}.
            let tol = 2e-2 * (rho_c / 1e4).powf(-2.0 / 3.0) + 2e-4;
            assert!(dm.abs() < tol && dr.abs() < tol, "{name} at log rho_c = {log_rho}: dM/M = {dm:.3e}, dR/R = {dr:.3e}, tol = {tol:.1e}");
            log_rho += 1.0;
        }
    }
}

/// Diagnostic: P(ρ, T_cold)/P_reference − 1, η and μ for He, C and O.
#[test]
#[ignore = "diagnostic"]
fn diag_pressure_ratio() {
    let coulomb = std::env::var("NO_COULOMB").is_err();
    let e = SahaEos { metals: MetalIonization::Saha, debye_huckel: coulomb };
    for sp in [Species::He4, Species::C12, Species::O16] {
        let comp = pure(sp);
        let z = match sp {
            Species::He4 => 2.0,
            Species::C12 => 6.0,
            _ => 8.0,
        };
        let r = Chandrasekhar { mu_e: mu_e(sp), z: if coulomb { z } else { 0.0 } };
        for log_rho in [0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0] {
            let rho: f64 = 10f64.powf(log_rho);
            let p0 = r.p((rho / r.rho(1.0)).cbrt());
            let lp = ln_pc_for(&e, &comp, rho, p0.ln());
            let st = e.state(lp, T_COLD.ln(), &comp).unwrap();
            eprintln!("log rho {log_rho}: P/P_ch - 1 = {:+.3e}  eta = {:.3e}  mu = {:.4}", (lp - p0.ln()).exp() - 1.0, st.eta, st.mu);
        }
    }
}

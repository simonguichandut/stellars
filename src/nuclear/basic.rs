//! Network with lumped reactions following MESA's `basic.net`: the pp chains, the CNO
//! cycles, and helium burning up to ²⁴Mg.
//!
//! | #  | reaction (lumped)                              | net                        |
//! |----|------------------------------------------------|----------------------------|
//! | 0  | p(p,e⁺ν)d(p,γ)³He                              | 3 p → ³He                  |
//! | 1  | p(e⁻p,ν)d(p,γ)³He  (pep)                       | 3 p → ³He                  |
//! | 2  | ³He(³He,2p)⁴He                                 | 2 ³He → ⁴He + 2 p          |
//! | 3  | ³He(α,γ)⁷Be(e⁻,ν)⁷Li(p,α)⁴He  (ppII)           | ³He + ⁴He + p → 2 ⁴He      |
//! | 4  | ³He(α,γ)⁷Be(p,γ)⁸B(e⁺ν)⁸Be(α)⁴He  (ppIII)      | ³He + ⁴He + p → 2 ⁴He      |
//! | 5  | ¹²C(p,γ)¹³N(e⁺ν)¹³C(p,γ)¹⁴N                    | ¹²C + 2p → ¹⁴N             |
//! | 6  | ¹⁴N(p,γ)¹⁵O(e⁺ν)¹⁵N(p,α)¹²C                    | ¹⁴N + 2p → ¹²C + ⁴He       |
//! | 7  | ¹⁴N(p,γ)¹⁵O(e⁺ν)¹⁵N(p,γ)¹⁶O                    | ¹⁴N + 2p → ¹⁶O             |
//! | 8  | ¹⁶O(p,γ)¹⁷F(e⁺ν)¹⁷O(p,α)¹⁴N                    | ¹⁶O + 2p → ¹⁴N + ⁴He       |
//! | 9  | ⁴He(αα,γ)¹²C                                   | 3 ⁴He → ¹²C                |
//! | 10 | ¹²C(α,γ)¹⁶O                                    | ¹²C + ⁴He → ¹⁶O            |
//! | 11 | ¹⁴N(α,γ)¹⁸F(e⁺ν)¹⁸O(α,γ)²²Ne, as ²⁰Ne ("lite") | ¹⁴N + 1.5 ⁴He → ²⁰Ne       |
//! | 12 | ¹⁶O(α,γ)²⁰Ne                                   | ¹⁶O + ⁴He → ²⁰Ne           |
//! | 13 | ²⁰Ne(α,γ)²⁴Mg                                  | ²⁰Ne + ⁴He → ²⁴Mg          |
//!
//! As in MESA, ³He + ⁴He is shared between ppII and ppIII by the fate of ⁷Be
//! (electron versus proton capture), and ¹⁴N + p between the CN and ON cycles by that
//! of ¹⁵N ((p,α) versus (p,γ)). Reaction 11, like MESA's `rn14ag_lite`, converts ¹⁴N
//! at helium ignition without following ¹⁸O and ²²Ne; its rate is that of ¹⁴N(α,γ).
//! Q values are the energy deposited locally (average neutrino energies removed);
//! ³He(p,e⁺ν)⁴He (hep, ~10⁻⁷ of pp) and the (α,p)(p,γ) channels, which matter only
//! above ~5×10⁸ K, are omitted.

use super::{NetResult, Network, rates, screening};
use crate::ad::{Ad, Real};
use crate::composition::{Composition, NSPEC, Species};
use crate::constants::{MEV, N_A};

const H1: usize = 0;
const HE3: usize = 1;
const HE4: usize = 2;
const C12: usize = 3;
const N14: usize = 4;
const O16: usize = 5;
const NE20: usize = 6;

const NREAC: usize = 14;

/// (deposited Q, neutrino energy) in MeV per lumped reaction.
const Q: [(f64, f64); NREAC] = [
    (6.670, 0.265),
    (5.493, 1.442),
    (12.860, 0.0),
    (18.981, 0.814),
    (13.085, 6.710),
    (11.008, 0.707),
    (14.020, 0.997),
    (21.181, 0.997),
    (3.554, 0.999),
    (7.275, 0.0),
    (7.162, 0.0),
    (13.161, 0.382),
    (4.730, 0.0),
    (9.317, 0.0),
];

/// Net change of molar abundances per unit of each lumped reaction.
const STOICH: [[f64; NSPEC]; NREAC] = [
    // H1   He3   He4   C12   N14   O16  Ne20  Mg24
    [-3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [2.0, -2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-2.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
    [-2.0, 0.0, 1.0, 1.0, -1.0, 0.0, 0.0, 0.0],
    [-2.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
    [-2.0, 0.0, 1.0, 0.0, 1.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -3.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, -1.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, -1.5, 0.0, -1.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 1.0, 0.0],
    [0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0],
];

/// Energy accounting: reactions 0–4 go to ε_pp, 5–8 to ε_CNO, 9– to ε_He.
const N_PP: usize = 5;
const N_HYDROGEN: usize = 9;

/// Temperature below which burning is negligible and skipped.
const T_MIN: f64 = 1.0e6;

#[derive(Debug, Default, Clone, Copy)]
pub struct Basic;

/// Abundance product of a reaction and its non-zero partial derivatives.
struct Product {
    value: f64,
    partials: [(usize, f64); 2],
}

fn two(a: usize, b: usize, y: &[f64; NSPEC]) -> Product {
    if a == b {
        Product { value: 0.5 * y[a] * y[a], partials: [(a, y[a]), (a, 0.0)] }
    } else {
        Product { value: y[a] * y[b], partials: [(a, y[b]), (b, y[a])] }
    }
}

impl Basic {
    fn eval<S: Real>(rho: S, t: S, comp: &Composition) -> NetResult<S> {
        let mut out = NetResult::zero();
        if t.re() < T_MIN {
            return out;
        }
        let y = comp.molar();
        let ye = comp.ye();
        let t9 = rates::T9::new(t);
        let sum_y = comp.abar().recip();
        let scr = |z1: f64, z2: f64| screening::chugunov(z1, z2, rho, t, sum_y, ye);
        // d ln f/dY_j from d ln f/dΣY and d ln f/dY_e.
        let dlnf = |d_sy: S, d_ye: S, j: usize| d_sy + d_ye * Species::ALL[j].z();
        let zero = S::from(0.0);

        // Branching of ⁷Be: electron capture (ppII) vs proton capture (ppIII), rates per
        // ⁷Be a = ρY_e λ_ec and b = ρY_H λ_pg f_scr(4, 1); f_II = a/(a + b) and its
        // composition derivatives through Y_e, Y_H and the screening.
        let (f_be7, dsy_be7, dye_be7) = scr(4.0, 1.0);
        let a_ec = rho * ye * rates::be7_ec(&t9);
        let b_pg = rho * y[H1] * rates::be7_p(&t9) * f_be7;
        let sum = a_ec + b_pg;
        let f2 = a_ec / sum;
        let mut df2 = [zero; NSPEC];
        for j in 0..NSPEC {
            let da = rho * rates::be7_ec(&t9) * Species::ALL[j].z();
            let mut db = b_pg * dlnf(dsy_be7, dye_be7, j);
            if j == H1 {
                db += rho * rates::be7_p(&t9) * f_be7;
            }
            df2[j] = (da * b_pg - a_ec * db) / (sum * sum);
        }
        // Branching of ¹⁵N: (p,γ) towards ¹⁶O; both channels share the screening.
        let n15_pg = rates::n15_pg(&t9);
        let f_on = n15_pg / (n15_pg + rates::n15_pa(&t9));

        // Screening: one pair of charges per reaction; the triple-α rate is screened
        // as α + α then α + ⁸Be.
        let charges: [&[(f64, f64)]; NREAC] = [
            &[(1.0, 1.0)],
            &[(1.0, 1.0)],
            &[(2.0, 2.0)],
            &[(2.0, 2.0)],
            &[(2.0, 2.0)],
            &[(6.0, 1.0)],
            &[(7.0, 1.0)],
            &[(7.0, 1.0)],
            &[(8.0, 1.0)],
            &[(2.0, 2.0), (2.0, 4.0)],
            &[(6.0, 2.0)],
            &[(7.0, 2.0)],
            &[(8.0, 2.0)],
            &[(10.0, 2.0)],
        ];
        let (n14p, he34) = (rates::n14_p(&t9), rates::he3_he4(&t9));
        let rate = [
            rates::pp(&t9),
            rates::pep(&t9),
            rates::he3_he3(&t9),
            he34,
            he34,
            rates::c12_p(&t9),
            n14p,
            n14p,
            rates::o16_p(&t9),
            rates::triple_alpha(&t9),
            rates::c12_ag(&t9),
            rates::n14_ag(&t9),
            rates::o16_ag(&t9),
            rates::ne20_ag(&t9),
        ];
        // Composition-dependent multipliers m_k and ∂m_k/∂Y_j: ρY_e for pep, the
        // branching fractions for ppII/ppIII and the CN/ON split.
        let one = S::from(1.0);
        let mut mult = [one; NREAC];
        let mut dmult = [[zero; NSPEC]; NREAC];
        mult[1] = rho * ye;
        for j in 0..NSPEC {
            dmult[1][j] = rho * Species::ALL[j].z();
        }
        mult[3] = f2;
        mult[4] = -f2 + 1.0;
        for j in 0..NSPEC {
            dmult[3][j] = df2[j];
            dmult[4][j] = -df2[j];
        }
        mult[6] = -f_on + 1.0;
        mult[7] = f_on;

        // Rates r_k = λ_k P_k(Y) m_k [mol g^-1 s^-1], with λ_k = ρ^{n−1} N_A^{n−1}<σv> ×
        // screening for n reactants and P_k the abundance product (with 1/n! for n
        // identical particles); dr_k/dY_j includes the screening dependence on ΣY, Y_e.
        let ya = y[HE4];
        let products: [Product; NREAC] = [
            two(H1, H1, &y),
            two(H1, H1, &y),
            two(HE3, HE3, &y),
            two(HE3, HE4, &y),
            two(HE3, HE4, &y),
            two(C12, H1, &y),
            two(N14, H1, &y),
            two(N14, H1, &y),
            two(O16, H1, &y),
            Product { value: ya * ya * ya / 6.0, partials: [(HE4, 0.5 * ya * ya), (HE4, 0.0)] },
            two(C12, HE4, &y),
            two(N14, HE4, &y),
            two(O16, HE4, &y),
            two(NE20, HE4, &y),
        ];
        let mut r = [zero; NREAC];
        let mut dr = [[zero; NSPEC]; NREAC];
        for k in 0..NREAC {
            let (mut f, mut d_sy, mut d_ye) = (one, zero, zero);
            for &(z1, z2) in charges[k] {
                let (fi, si, ei) = scr(z1, z2);
                f *= fi;
                d_sy += si;
                d_ye += ei;
            }
            let density = if k == 9 { rho * rho } else { rho };
            let lam = density * rate[k] * f;
            let p = &products[k];
            r[k] = lam * mult[k] * p.value;
            for &(j, d) in &p.partials {
                dr[k][j] += lam * mult[k] * d;
            }
            for j in 0..NSPEC {
                dr[k][j] += lam * (mult[k] * dlnf(d_sy, d_ye, j) + dmult[k][j]) * p.value;
            }
        }

        for k in 0..NREAC {
            for s in 0..NSPEC {
                if STOICH[k][s] == 0.0 {
                    continue;
                }
                out.dydt[s] += r[k] * STOICH[k][s];
                for j in 0..NSPEC {
                    out.jac[s][j] += dr[k][j] * STOICH[k][s];
                }
            }
            let e = r[k] * (N_A * MEV);
            if k < N_PP {
                out.eps_pp += e * Q[k].0;
            } else if k < N_HYDROGEN {
                out.eps_cno += e * Q[k].0;
            } else {
                out.eps_he += e * Q[k].0;
            }
            out.eps_nu += e * Q[k].1;
        }
        out.eps_nuc = out.eps_pp + out.eps_cno + out.eps_he;
        out
    }
}

impl Network for Basic {
    fn rates(&self, rho: f64, t: f64, comp: &Composition) -> NetResult {
        Self::eval(rho, t, comp)
    }

    fn rates_ad(&self, rho: Ad, t: Ad, comp: &Composition) -> NetResult<Ad> {
        Self::eval(rho, t, comp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad::{DualNum, grad, seed};
    use proptest::prelude::*;

    #[test]
    fn q_values_match_mass_excesses() {
        // Atomic mass excesses [MeV] (AME2020); with atomic masses, positron
        // annihilation is included automatically.
        let excess = [7.288_971, 14.931_218, 2.424_916, 0.0, 2.863_417, -4.737_002, -7.041_931, -13.933_567];
        for (k, (q_dep, q_nu)) in Q.iter().enumerate() {
            let q: f64 = -(0..NSPEC).map(|s| STOICH[k][s] * excess[s]).sum::<f64>();
            assert!((q_dep + q_nu - q).abs() < 0.01, "reaction {k}: Q = {} vs {q}", q_dep + q_nu);
        }
    }

    #[test]
    fn solar_core_rate() {
        let comp = Composition::scaled_solar(0.35, 0.02, 1.0e-5);
        let net = Basic.rates(150.0, 1.5e7, &comp);
        assert!(net.eps_pp > 5.0 && net.eps_pp < 30.0, "eps_pp = {}", net.eps_pp);
        // AD and plain evaluations agree.
        let ad = Basic.rates_ad(Ad::from(150.0), seed(1.5e7f64.ln(), 0).exp(), &comp);
        assert!((ad.eps_nuc.re / net.eps_nuc - 1.0).abs() < 1e-14);
        assert!(grad(&ad.eps_nuc)[0] > 0.0);
    }

    #[test]
    fn cn_cycle_leaks_to_oxygen() {
        // Without ¹²C and ¹⁶O, ¹⁴N + p feeds ¹⁶O with the ¹⁵N(p,γ)/(p,γ + p,α)
        // branching, ≈ 1/2000 at CNO-burning temperatures.
        let mut comp = Composition::scaled_solar(0.6, 0.04, 1.0e-5);
        comp.x_other += comp.x[C12] + comp.x[O16];
        comp.x[C12] = 0.0;
        comp.x[O16] = 0.0;
        let net = Basic.rates(80.0, 2.2e7, &comp);
        let f = net.dydt[O16] / -net.dydt[N14];
        assert!((2e-4..1e-3).contains(&f), "ON branching = {f:e}");
    }

    #[test]
    fn no_burning_below_threshold() {
        let comp = Composition::scaled_solar(0.7, 0.02, 1.0e-5);
        let net = Basic.rates(1.0, 5.0e5, &comp);
        assert_eq!(net.eps_nuc, 0.0);
        assert!(net.dydt.iter().all(|&d| d == 0.0));
    }

    /// A helium-burning mixture (no hydrogen).
    fn helium_mix(he4: f64, c12: f64, o16: f64) -> Composition {
        let mut c = Composition::scaled_solar(0.0, 0.02, 0.0);
        let rest = 1.0 - c.x_other - c.x[N14];
        let sum = he4 + c12 + o16;
        c.x[HE4] = rest * he4 / sum;
        c.x[C12] = rest * c12 / sum;
        c.x[O16] = rest * o16 / sum;
        c
    }

    #[test]
    fn helium_burning_core() {
        // Core helium burning at T = 10⁸ K, ρ = 10⁴: triple-α energy generation against
        // the classic resonant form ε = 5.09×10¹¹ ρ² Y³ T₈⁻³ exp(−44.027/T₈) erg/g/s,
        // times weak screening (≈ 1.3 here).
        let comp = helium_mix(0.98, 0.0, 0.0);
        let (rho, t8) = (1.0e4f64, 1.0f64);
        let net = Basic.rates(rho, t8 * 1e8, &comp);
        let y = comp.x[HE4];
        let classic = 5.09e11 * rho * rho * y.powi(3) * t8.powi(-3) * (-44.027 / t8).exp();
        let ratio = net.eps_he / classic;
        assert!((1.0..1.8).contains(&ratio), "eps_He = {}, classic = {classic}", net.eps_he);
        assert_eq!(net.eps_pp + net.eps_cno, 0.0);
        // ¹⁴N(α,γ) proceeds on the helium-burning timescale and feeds ²⁰Ne.
        let tau_n14 = comp.molar()[N14] / -net.dydt[N14];
        let tau_he = comp.molar()[HE4] / -net.dydt[HE4];
        assert!((0.1..10.0).contains(&(tau_n14 / tau_he)), "tau(N14) = {tau_n14:e}, tau(He4) = {tau_he:e}");
        assert!((net.dydt[NE20] + net.dydt[N14]).abs() < 1e-12 * net.dydt[N14].abs());
        // Late in core helium burning, α captures on ¹²C compete with triple-α.
        let late = Basic.rates(1.0e4, 1.5e8, &helium_mix(0.2, 0.5, 0.3));
        assert!(late.dydt[O16] > 0.0 && late.dydt[NE20] > 0.0);
        assert!(late.dydt[O16] > 0.1 * late.dydt[C12].abs());
    }

    proptest! {
        /// The same checks in helium-burning conditions.
        #[test]
        fn conservation_and_jacobian_helium(
            t in 6.0e7f64..5.0e8, rho in 10.0f64..1.0e6, he4 in 0.05f64..1.0, c12 in 0.0f64..0.5, o16 in 0.0f64..0.5,
        ) {
            let comp = helium_mix(he4, c12, o16);
            let net = Basic.rates(rho, t, &comp);
            let dmass: f64 = Species::ALL.iter().map(|s| s.a() * net.dydt[s.idx()]).sum();
            let scale: f64 = net.dydt.iter().map(|d| d.abs()).sum::<f64>().max(1e-300);
            prop_assert!(dmass.abs() < 1e-12 * scale);
            let y = comp.molar();
            let at = |yy: [f64; NSPEC]| {
                let mut c = comp;
                c.x = std::array::from_fn(|i| yy[i] * Species::ALL[i].a());
                Basic.rates(rho, t, &c).dydt
            };
            let jac_scale = net.jac.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
            for j in 0..NSPEC {
                let h = 1e-4 * y[j].max(1e-6);
                let (mut yp, mut ym) = (y, y);
                yp[j] += h;
                ym[j] -= h;
                let (fp, fm) = (at(yp), at(ym));
                for i in 0..NSPEC {
                    let fd = (fp[i] - fm[i]) / (2.0 * h);
                    let tol = 1e-7 * (fd.abs() + net.jac[i][j].abs()) + 1e-13 * (fp[i].abs() + fm[i].abs()) / h + 1e-10 * jac_scale;
                    prop_assert!((fd - net.jac[i][j]).abs() <= tol, "jac[{}][{}] = {} vs fd {}", i, j, net.jac[i][j], fd);
                }
            }
        }

        /// Mass (baryon number) is conserved, the Jacobian matches finite differences
        /// of dY/dt, and the AD and plain evaluations agree.
        #[test]
        fn conservation_and_jacobian(
            t in 6.0e6f64..4.0e7, rho in 0.1f64..500.0, x in 0.0f64..0.75, he3 in 0.0f64..1e-3,
        ) {
            let comp = Composition::scaled_solar(x, 0.02, he3);
            let net = Basic.rates(rho, t, &comp);
            let dmass: f64 = Species::ALL.iter().map(|s| s.a() * net.dydt[s.idx()]).sum();
            let scale: f64 = net.dydt.iter().map(|d| d.abs()).sum::<f64>().max(1e-300);
            prop_assert!(dmass.abs() < 1e-12 * scale);

            // Rates are polynomial in each Y except for the ⁷Be branching (rational,
            // smooth): centred differences with h = 10⁻⁴ Y are accurate to ~10⁻⁸.
            let y = comp.molar();
            let at = |yy: [f64; NSPEC]| {
                let mut c = comp;
                c.x = std::array::from_fn(|i| yy[i] * Species::ALL[i].a());
                Basic.rates(rho, t, &c).dydt
            };
            let jac_scale = net.jac.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
            for j in 0..NSPEC {
                let h = 1e-4 * y[j].max(1e-6);
                let (mut yp, mut ym) = (y, y);
                yp[j] += h;
                ym[j] -= h;
                let (fp, fm) = (at(yp), at(ym));
                for i in 0..NSPEC {
                    let fd = (fp[i] - fm[i]) / (2.0 * h);
                    let tol = 1e-8 * (fd.abs() + net.jac[i][j].abs()) + 1e-13 * (fp[i].abs() + fm[i].abs()) / h + 1e-10 * jac_scale;
                    prop_assert!((fd - net.jac[i][j]).abs() <= tol, "jac[{}][{}] = {} vs fd {}", i, j, net.jac[i][j], fd);
                }
            }
            let ad = Basic.rates_ad(Ad::from(rho), Ad::from(t), &comp);
            prop_assert!((ad.eps_nuc.re - net.eps_nuc).abs() <= 1e-14 * net.eps_nuc.abs());
        }
    }
}

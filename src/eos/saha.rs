//! Ions + electrons + radiation, with Saha ionization of H, He and the metals.
//!
//! Electrons are an ideal Fermi gas of arbitrary degeneracy and (mild) relativity
//! (see `fermi`). The unknown of the inner solve is η = μ_e/kT, in terms of which the
//! Saha equations read n_{j+1}/n_j = (g_{j+1}/g_j) e^{−χ_j/kT − η}: the usual
//! 2(2πm_e kT/h²)^{3/2}/n_e is e^{−η} in the non-degenerate limit, and this form keeps
//! the EOS derived from one free energy when the electrons become degenerate.
//!
//! Every ionization stage of H, He, C, N, O and of a representative mixture standing in
//! for the "other" metals (Ne, Na, Mg, Si, S, Ca, Fe in GS98 proportions) is followed,
//! with statistical-weight ratios of one except for H and He. In the photosphere the
//! free electrons then come from the easily ionized metals (Na, Ca, Mg, Fe, Si), as in
//! the real Sun; treating metals as fully ionized there instead overestimates n_e by
//! ~100× and suppresses hydrogen ionization in the superadiabatic layer. (The old
//! behaviour is available as `MetalIonization::Full`.) Pressure ionization is mimicked by lowering
//! the ionization potentials by the ion-sphere energy Δχ = Z e² / r_e, with
//! r_e = (3 / 4π n_e)^{1/3}, and by an occupation probability for each bound state,
//! ln w = −ln(1 + x⁸) − (x/2)³ − (x/4)¹² with x = 2Δχ/χ, which removes bound states once
//! Δχ ≳ χ/2. Without it, pure Saha leaves ~5% of H neutral in the solar core. The
//! cubic term mimics the Hummer–Mihalas hard-sphere factor exp(−(4π/3) n (2a)³) for
//! orbits of size a = e²/2χ (x ∝ a/r_e): it falls exponentially with density, which is
//! needed in degenerate matter, where the Saha factor e^{−η} (η ≫ 1) would otherwise
//! make the gas recombine at any density. The cubic alone loses to e^{−η} ∝ e^{−E_F/kT}
//! at low T, so the (x/4)¹² term removes a state outright once its orbit exceeds about
//! one electron-sphere radius (cold C/O white dwarfs). Neither correction is derived from a free
//! energy, so the EOS is only approximately thermodynamically consistent where they
//! matter (partial pressure ionization).
//!
//! The basic quantities ρ(P, T) and h(P, T) are computed generically; c_P, δ and ∇_ad
//! are their exact derivatives, obtained by evaluating them with dual numbers in
//! (ln P, ln T). For the differentiated state these are nested inside the outer
//! dual numbers of the structure solve.

use std::f64::consts::PI;

use num_dual::{Dual64, DualSVec};

use super::fermi::{self, ElectronGas};
use super::{Eos, EosState};
use crate::ad::{self, Ad, Real};
use crate::composition::Composition;
use crate::constants::*;
use crate::error::{PhysResult, PhysicsError};

/// An element: ionization potentials of each stage [eV] and the factors
/// 2 g_{j+1}/g_j of the Saha equation (1 for the metals: partition functions are not
/// modelled).
struct Element {
    a: f64,
    chi: &'static [f64],
    g: &'static [f64],
}

const ONES: [f64; 26] = [1.0; 26];
const H: Element = Element { a: 1.007_825, chi: &[13.598_434], g: &[1.0] };
const HE: Element = Element { a: 4.002_602, chi: &[24.587_389, 54.417_765], g: &[4.0, 1.0] };
const C: Element = Element { a: 12.0, chi: &[11.260, 24.383, 47.888, 64.494, 392.09, 489.99], g: &ONES };
const N: Element = Element { a: 14.003, chi: &[14.534, 29.601, 47.445, 77.474, 97.890, 552.07, 667.05], g: &ONES };
const O: Element = Element {
    a: 15.995,
    chi: &[13.618, 35.121, 54.936, 77.414, 113.90, 138.12, 739.29, 871.41],
    g: &ONES,
};
const NE: Element = Element {
    a: 20.18,
    chi: &[21.565, 40.963, 63.45, 97.12, 126.21, 157.93, 207.28, 239.10, 1195.8, 1362.2],
    g: &ONES,
};
const NA: Element = Element {
    a: 22.99,
    chi: &[5.139, 47.286, 71.62, 98.94, 138.40, 172.18, 208.50, 264.25, 299.86, 1465.1, 1648.7],
    g: &ONES,
};
const MG: Element = Element {
    a: 24.305,
    chi: &[7.646, 15.035, 80.144, 109.27, 141.27, 186.76, 225.02, 265.96, 328.06, 367.50, 1761.8, 1962.7],
    g: &ONES,
};
const SI: Element = Element {
    a: 28.086,
    chi: &[8.152, 16.346, 33.493, 45.142, 166.77, 205.27, 246.5, 303.54, 351.12, 401.37, 476.36, 523.42, 2437.6, 2673.2],
    g: &ONES,
};
const S: Element = Element {
    a: 32.06,
    chi: &[
        10.360, 23.338, 34.79, 47.222, 72.595, 88.053, 280.95, 328.75, 379.55, 447.5, 504.8, 564.44, 652.2, 707.01,
        3223.8, 3494.2,
    ],
    g: &ONES,
};
const CA: Element = Element {
    a: 40.078,
    chi: &[
        6.113, 11.872, 50.913, 67.27, 84.50, 108.78, 127.2, 147.24, 188.54, 211.27, 591.6, 658.2, 728.6, 817.6,
        894.5, 974.0, 1087.0, 1157.8, 5128.9, 5469.9,
    ],
    g: &ONES,
};
const FE: Element = Element {
    a: 55.845,
    chi: &[
        7.902, 16.199, 30.651, 54.91, 75.0, 99.1, 124.98, 151.06, 233.6, 262.1, 290.9, 330.8, 361.0, 392.2, 456.2,
        489.3, 1262.7, 1357.8, 1460.0, 1575.6, 1687.0, 1798.4, 1950.4, 2045.8, 8828.0, 9277.7,
    ],
    g: &ONES,
};
/// Mass fractions of the "other metals" mixture (GS98, Ar folded into Ne, Al into Mg,
/// Ni into Fe).
const OTHER_MIX: [(&Element, f64); 7] =
    [(&NE, 0.35), (&NA, 0.007), (&MG, 0.14), (&SI, 0.14), (&S, 0.10), (&CA, 0.013), (&FE, 0.25)];
const MAX_STAGES: usize = 26;
const N_ELEMENTS: usize = 5 + OTHER_MIX.len();

/// How the metals are ionized.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MetalIonization {
    /// Saha equation for every stage.
    #[default]
    Saha,
    /// Fully ionized everywhere.
    Full,
}

#[derive(Debug, Clone, Copy)]
pub struct SahaEos {
    pub metals: MetalIonization,
    /// Debye–Hückel non-ideal correction: ionization potentials lowered by
    /// Z e²/max(λ_D, r_e) (instead of the ion-sphere value Z e²/r_e), and the Coulomb
    /// pressure P_C = −kT/(24π λ³) with internal energy 3P_C/ρ, from the same free
    /// energy. The occupation probabilities (pressure ionization) keep the r_e scale.
    pub debye_huckel: bool,
}

impl Default for SahaEos {
    fn default() -> Self {
        Self { metals: MetalIonization::Saha, debye_huckel: true }
    }
}

/// Number abundances [mol g⁻¹] of the elements.
struct Mixture {
    nu: [f64; N_ELEMENTS],
    elements: [&'static Element; N_ELEMENTS],
}

impl Mixture {
    fn new(comp: &Composition) -> Self {
        use crate::composition::Species::*;
        let mut nu = [0.0; N_ELEMENTS];
        let mut elements = [&H; N_ELEMENTS];
        nu[0] = comp.get(H1) / H.a;
        nu[1] = comp.get(He3) / 3.016 + comp.get(He4) / HE.a;
        for (i, (sp, el)) in [(C12, &C), (N14, &N), (O16, &O)].into_iter().enumerate() {
            nu[2 + i] = comp.get(sp) / el.a;
            elements[2 + i] = el;
        }
        elements[1] = &HE;
        for (i, (el, f)) in OTHER_MIX.iter().enumerate() {
            nu[5 + i] = comp.x_other * f / el.a;
            // Network ²⁰Ne and ²⁴Mg (helium-burning products) join the inert Ne and Mg.
            if el.a == NE.a {
                nu[5 + i] += comp.get(Ne20) / NE.a;
            } else if el.a == MG.a {
                nu[5 + i] += comp.get(Mg24) / MG.a;
            }
            elements[5 + i] = el;
        }
        Self { nu, elements }
    }

    fn ions(&self) -> f64 {
        self.nu.iter().sum()
    }

    /// Electrons per gram [mol g⁻¹] if everything were fully ionized.
    fn electrons_full(&self) -> f64 {
        self.nu.iter().zip(&self.elements).map(|(n, e)| n * e.chi.len() as f64).sum()
    }

    /// ⟨Z²⟩/⟨Z⟩ of the fully ionized mixture: the ions' share of Debye screening is
    /// Σ n_j Z_j² = n_e Z_eff.
    fn z_eff(&self) -> f64 {
        let z2: f64 = self.nu.iter().zip(&self.elements).map(|(n, e)| n * (e.chi.len() as f64).powi(2)).sum();
        z2 / self.electrons_full()
    }
}

#[derive(Debug, Clone, Copy)]
struct Ionization<S> {
    /// Coulomb pressure [dyn cm⁻²] (zero without the Debye–Hückel correction).
    p_coul: S,
    /// Coulomb energy density [erg cm⁻³].
    u_coul: S,
    /// Ionized fraction of hydrogen.
    xh: S,
    /// Free electrons [mol g⁻¹].
    ye: S,
    /// Ionization energy [erg g⁻¹].
    e_ion: S,
    /// Free electrons.
    gas: ElectronGas<S>,
}

#[derive(Debug, Clone, Copy)]
struct Base<S> {
    rho: S,
    h: S,
    xh: S,
    mu: S,
    eta: S,
}

/// Scale of the steep term in the occupation probability: a bound state whose
/// orbit exceeds a few electron-sphere radii (x ≳ X_DISSOLVE) is removed outright.
/// Without it, at strong degeneracy the Saha factor e^{−η} ∝ e^{−E_F/kT} beats the
/// temperature-independent hard-sphere term and forces recombination of, e.g., the
/// carbon K shell at ρ ~ 10⁶ g cm⁻³ and T ≲ 10⁶ K, where no bound state can exist.
const X_DISSOLVE: f64 = 4.0;

/// ln of the occupation probability of a bound stage with ionization potential `chi`
/// [eV] and ionization-potential lowering `dchi_j` [erg]; zero where negligible.
fn ln_occupation<S: Real>(chi: f64, dchi_j: S) -> S {
    let x = dchi_j * (2.0 / (chi * EV));
    if x.re() < 1e-5 {
        S::from(0.0)
    } else {
        -(x.powi(8) + 1.0).ln() - (x * 0.5).powi(3) - (x * (1.0 / X_DISSOLVE)).powi(12)
    }
}

/// Saha ratio ln(n_{j+1}/n_j) for stage j; `ln_phi` = −η − ln 2.
/// `dchi` is the lowering of the ionization potential of a singly charged ion and
/// `dchi_w` the energy scale of the occupation probabilities.
fn stage_ratio<S: Real>(el: &Element, j: usize, ln_phi: S, inv_kt: S, dchi: S, dchi_w: S) -> S {
    let mut lr = ln_phi - (-dchi * (j + 1) as f64 + el.chi[j] * EV) * inv_kt
        - ln_occupation(el.chi[j], dchi_w * (j + 1) as f64);
    if j + 1 < el.chi.len() {
        lr += ln_occupation(el.chi[j + 1], dchi_w * (j + 2) as f64);
    }
    if el.g[j] != 1.0 {
        lr += el.g[j].ln();
    }
    ad::clamp(lr, -700.0, 700.0)
}

/// Fractions of each ionization stage of one element; returns (mean charge,
/// ionization energy per atom [eV], ionized fraction of the first stage).
///
/// Populations are found in f64 first; only the stages within e⁻³⁵ of the most
/// populated one are then evaluated in `S` arithmetic (usually two or three).
fn element_stages<S: Real>(el: &Element, ln_phi: S, inv_kt: S, dchi: S, dchi_w: S) -> (S, S, S) {
    // All stages are scanned: with occupation probabilities the populations are not
    // log-concave in j (under pressure ionization the bare nucleus, which has no bound
    // states to destroy, can be populated after a long run of suppressed stages).
    let n = el.chi.len();
    let mut l = [0.0; MAX_STAGES + 1];
    let mut top = 0.0f64;
    for j in 0..n {
        let lr = stage_ratio(el, j, ln_phi.re(), inv_kt.re(), dchi.re(), dchi_w.re());
        l[j + 1] = l[j] + lr;
        top = top.max(l[j + 1]);
    }
    let (Some(lo), Some(hi)) = (
        l[..=n].iter().position(|&v| v >= top - 35.0),
        l[..=n].iter().rposition(|&v| v >= top - 35.0),
    ) else {
        let nan = S::from(f64::NAN);
        return (nan, nan, nan);
    };

    let zero = S::from(0.0);
    let (mut ls, mut chi_cum) = (zero, el.chi[..lo].iter().sum::<f64>());
    let top_s = S::from(l[lo] - top);
    let (mut sum, mut charge, mut energy, mut f0) = (zero, zero, zero, zero);
    for j in lo..=hi {
        if j > lo {
            ls += stage_ratio(el, j - 1, ln_phi, inv_kt, dchi, dchi_w);
            chi_cum += el.chi[j - 1];
        }
        let f = (ls + top_s).exp();
        sum += f;
        charge += f * j as f64;
        energy += f * chi_cum;
        if j == 0 {
            f0 = f;
        }
    }
    (charge / sum, energy / sum, -(f0 / sum) + 1.0)
}

/// Value, gradient and Hessian of a function of the four ionization variables
/// v = (−η − ln 2, 1/kT, Δχ/kT, Δχ_w).
#[derive(Debug, Clone, Copy, Default)]
struct Jet {
    v: f64,
    g: [f64; 4],
    h: [[f64; 4]; 4],
}

impl Jet {
    fn add_scaled(&mut self, other: &Jet, c: f64) {
        self.v += c * other.v;
        for k in 0..4 {
            self.g[k] += c * other.g[k];
            for q in 0..4 {
                self.h[k][q] += c * other.h[k][q];
            }
        }
    }

    /// f(v₀ + dv) to second order, which is exact for the dual numbers used here:
    /// their infinitesimal parts square to zero within each nesting level.
    fn compose<S: Real>(&self, dv: &[S; 4]) -> S {
        let mut out = S::from(self.v);
        for i in 0..4 {
            if self.g[i] != 0.0 {
                out += dv[i] * self.g[i];
            }
            for j in 0..4 {
                if self.h[i][j] != 0.0 {
                    out += dv[i] * dv[j] * (0.5 * self.h[i][j]);
                }
            }
        }
        out
    }
}

/// Mean charge and ionization energy [eV] of one element, as jets.
///
/// With n_j the population of stage j, ln(n_j/n_0) = L_j(v) where
///   L_j = j v₁ − C_j v₂ + T_j v₃ + lw_j(v₄) − lw_0(v₄) + Σ_{i<j} ln g_i,
/// C_j = Σ_{i<j} χ_i, T_j = j(j+1)/2 and lw the ln occupation probabilities. For a
/// stage average A = ⟨a⟩ the derivatives are moments of the populations:
///   ∂A/∂v_k = Cov(a, L_k),   ∂²A/∂v_k∂v_l = E[(a−A)(L_k−L̄_k)(L_l−L̄_l)] + Cov(a, L_kl).
fn element_jets(el: &Element, v: [f64; 4], order: usize) -> (Jet, Jet) {
    let n = el.chi.len();
    let d = v[3];
    // ln occupation probability of stage j and its first two derivatives in Δχ_w.
    let lw = |j: usize| -> [f64; 3] {
        if j == n {
            return [0.0; 3];
        }
        let x = d * 2.0 * (j + 1) as f64 / (el.chi[j] * EV);
        if x < 1e-5 {
            return [0.0; 3];
        }
        let u = x.powi(8);
        // −(x/2)³ = −k d³ and −(x/X_DISSOLVE)¹² = −e (a pure power of d).
        let k = (0.5 * x / d).powi(3);
        let e = (x / X_DISSOLVE).powi(12);
        [
            -u.ln_1p() - k * d * d * d - e,
            -8.0 * u / (d * (1.0 + u)) - 3.0 * k * d * d - 12.0 * e / d,
            8.0 * u * (u - 7.0) / (d * d * (1.0 + u) * (1.0 + u)) - 6.0 * k * d - 132.0 * e / (d * d),
        ]
    };
    let lw0 = lw(0);
    let mut l = [0.0; MAX_STAGES + 1];
    let mut cum = [0.0; MAX_STAGES + 1];
    let mut lng = 0.0;
    let mut top = f64::MIN;
    // All stages are scanned: populations are not log-concave in j (see
    // `element_stages`).
    let last = n;
    for j in 0..=n {
        if j > 0 {
            cum[j] = cum[j - 1] + el.chi[j - 1];
            lng += el.g[j - 1].ln();
        }
        let t = (j * (j + 1) / 2) as f64;
        // ln w₀ is a common offset and is left out of the values: under strong pressure
        // ionization it is huge (|ln w₀| ≫ 10¹⁰) and would swamp the f64 differences.
        l[j] = j as f64 * v[0] - cum[j] * EV * v[1] + t * v[2] + lw(j)[0] + lng;
        top = top.max(l[j]);
    }
    // Populated window and normalized weights. (Non-finite inputs give no window: NaN
    // jets, which the callers turn into an error.)
    let (Some(lo), Some(hi)) =
        ((0..=last).find(|&j| l[j] >= top - 40.0), (0..=last).rev().find(|&j| l[j] >= top - 40.0))
    else {
        let nan = Jet { v: f64::NAN, ..Default::default() };
        return (nan, nan);
    };
    let m = hi - lo + 1;
    let mut wt = [0.0; MAX_STAGES + 1];
    let mut wsum = 0.0;
    for i in 0..m {
        wt[i] = (l[lo + i] - top).exp();
        wsum += wt[i];
    }
    let mut charge = Jet::default();
    let mut energy = Jet::default();
    for i in 0..m {
        wt[i] /= wsum;
        charge.v += wt[i] * (lo + i) as f64;
        energy.v += wt[i] * cum[lo + i];
    }
    if order == 0 {
        return (charge, energy);
    }
    // Centred stage variables: dL/dv_k and d²L/dv₄².
    let mut dl = [[0.0; 4]; MAX_STAGES + 1];
    let mut d2l = [0.0; MAX_STAGES + 1];
    let (mut lbar, mut d2bar) = ([0.0; 4], 0.0);
    for i in 0..m {
        let j = lo + i;
        let w = lw(j);
        dl[i] = [j as f64, -cum[j] * EV, (j * (j + 1) / 2) as f64, w[1] - lw0[1]];
        d2l[i] = w[2] - lw0[2];
        for k in 0..4 {
            lbar[k] += wt[i] * dl[i][k];
        }
        d2bar += wt[i] * d2l[i];
    }
    for (jet, a) in [(&mut charge, &|j: usize| j as f64), (&mut energy, &|j: usize| cum[j])] as [(&mut Jet, &dyn Fn(usize) -> f64); 2] {
        for i in 0..m {
            let da = wt[i] * (a(lo + i) - jet.v);
            if da == 0.0 {
                continue;
            }
            let c: [f64; 4] = std::array::from_fn(|k| dl[i][k] - lbar[k]);
            for k in 0..4 {
                jet.g[k] += da * c[k];
                if order >= 2 {
                    for q in k..4 {
                        jet.h[k][q] += da * c[k] * c[q];
                    }
                }
            }
            if order >= 2 {
                jet.h[3][3] += da * (d2l[i] - d2bar);
            }
        }
        for k in 0..4 {
            for q in 0..k {
                jet.h[k][q] = jet.h[q][k];
            }
        }
    }
    (charge, energy)
}

/// Coulomb (plasma) correction: pressure, energy density and the lowering of
/// ionization potentials.
struct Coulomb<S> {
    p: S,
    u: S,
    lowering: S,
}

/// Plasma free energy F/V = n_i kT f(Γ), with the Chabrier & Potekhin (1998, eq. 28) fit
/// to the one-component plasma: f → −Γ^{3/2}/√3 (Debye–Hückel) for Γ ≪ 1 and
/// → −0.905 Γ for Γ ≫ 1.
///
/// Γ is defined through the Debye wavenumber, k_D² = 4π e² n_e (θ_e + Z_eff)/kT, as
/// Γ = (√3 k_D³/(12π n_i))^{2/3} with n_i = n_e/Z_eff, so that the weak limit is the
/// multi-component Debye–Hückel F/V = −kT k_D³/(12π). θ_e = (∂ ln n_e/∂η)_T measures
/// how much the electrons take part in screening: 1 when non-degenerate, 3/(2η) when
/// degenerate. It is written as a function of ψ = n_e λ³/2 (λ the electron thermal
/// wavelength), θ = (1 + 0.775 ψ + 0.5233 ψ²)^{−1/3}, within 2.2% of the
/// non-relativistic F_{−1/2}/(2F_{1/2}) and exact in both limits. Then F is an explicit
/// function of (n_e, T), and pressure, energy and lowering derived from it are exactly
/// consistent. With degenerate electrons, Γ is the ion OCP coupling Z² e²/(a_i kT).
///
/// Γ ∝ n_e^{1/3} (θ + Z_eff)/T and ψ ∝ n_e T^{−3/2}; with D = ψ θ'(ψ)/(θ + Z_eff),
/// P = n_i kT u (1/3 + D), U/V = n_i kT u (1 + 3D/2), u = Γ df/dΓ, and the lowering
/// −∂F/∂N_e = −(kT/Z_eff)(f + u(1/3 + D)).
fn coulomb<S: Real>(ne: S, kt: S, z_eff: f64) -> Coulomb<S> {
    const C1: f64 = 0.775;
    const C2: f64 = 0.5233;
    let lambda3 = (kt * (2.0 * PI * M_E)).sqrt().recip().powi(3) * H_PLANCK.powi(3);
    let psi = ne * lambda3 * 0.5;
    let theta = (psi * C1 + psi * psi * C2 + 1.0).powf(-1.0 / 3.0);
    // ψ θ'(ψ) = −θ⁴ ψ (C1 + 2 C2 ψ)/3.
    let d = -theta.powi(4) * psi * (psi * (2.0 * C2) + C1) / ((theta + z_eff) * 3.0);
    let k_d = (ne * (4.0 * PI * E2) * (theta + z_eff) / kt).sqrt();
    let n_i = ne / z_eff;
    let gamma = (k_d.powi(3) * 3.0f64.sqrt() / (n_i * (12.0 * PI))).powf(2.0 / 3.0);
    let (f, u) = ocp_free_energy(gamma);
    let third = d + 1.0 / 3.0;
    Coulomb {
        p: n_i * kt * u * third,
        u: n_i * kt * u * (d * 1.5 + 1.0),
        lowering: -(kt / z_eff) * (f + u * third),
    }
}

/// The Chabrier & Potekhin (1998) one-component-plasma free energy per ion in units of
/// kT, f(Γ), and the internal energy u = Γ df/dΓ.
pub(crate) fn ocp_free_energy<S: Real>(gamma: S) -> (S, S) {
    const A1: f64 = -0.9052;
    const A2: f64 = 0.6322;
    let a3 = -(3.0f64.sqrt()) / 2.0 - A1 / A2.sqrt();
    let u = gamma.powf(1.5) * ((gamma + A2).sqrt().recip() * A1 + (gamma + 1.0).recip() * a3);
    let f = if gamma.re() < 1e-3 {
        // Series: the closed form cancels to round-off at small Γ.
        let b = A1 / (2.0 * A2.powf(1.5)) + a3;
        -gamma.powf(1.5) / 3.0f64.sqrt() - gamma.powf(2.5) * (0.4 * b)
    } else {
        let sg = gamma.sqrt();
        ((gamma * (gamma + A2)).sqrt() - (sg / A2.sqrt()).asinh() * A2) * A1 + (sg - sg.atan()) * (2.0 * a3)
    };
    (f, u)
}

fn ionize<S: Real>(t: S, eta: S, mix: &Mixture, eos: &SahaEos) -> Ionization<S> {
    let kt = t * K_B;
    let inv_kt = kt.recip();
    let gas = fermi::electron_gas(eta, t);
    let ne = gas.n;
    let r_e = (ne * FOUR_PI / 3.0).recip().cbrt();
    let dchi_w = r_e.recip() * E2;
    let (dchi, p_coul, u_coul) = if eos.debye_huckel {
        let c = coulomb(ne, kt, mix.z_eff());
        // The lowering never exceeds that of the ion sphere of one electron.
        (-ad::max2(-c.lowering, -dchi_w), c.p, c.u)
    } else {
        (dchi_w, S::from(0.0), S::from(0.0))
    };
    // The weights `Element::g` are 2g_{j+1}/g_j, including the electron spin factor,
    // which e^{−η} = 2 (2π m_e kT/h²)^{3/2}/n_e (non-degenerate) also contains: so
    // ln Φ = ln[(2π m_e kT/h²)^{3/2}/n_e] = −η − ln 2.
    let ln_phi = -eta - std::f64::consts::LN_2;
    let (mut ye, mut e_ion, mut xh) = (S::from(0.0), S::from(0.0), S::from(0.0));
    let vars = [ln_phi, inv_kt, dchi * inv_kt, dchi_w];
    let v0 = vars.map(|x| x.re());
    let dv = vars.map(|x| x - x.re());
    let (mut metal_ye, mut metal_e) = (Jet::default(), Jet::default());
    for (i, (nu, el)) in mix.nu.iter().zip(&mix.elements).enumerate() {
        if *nu == 0.0 && i > 0 {
            continue;
        }
        if i >= 2 && eos.metals == MetalIonization::Full {
            ye += S::from(nu * el.chi.len() as f64);
            continue;
        }
        if i >= 2 {
            // Metals: exact second-order jets from population moments, summed over
            // elements in f64 and composed once below; H and He are evaluated directly.
            let (charge, energy) = element_jets(el, v0, <S as num_dual::DualNum>::NDERIV);
            metal_ye.add_scaled(&charge, *nu);
            metal_e.add_scaled(&energy, *nu);
            continue;
        }
        let (charge, energy, first) = element_stages(el, ln_phi, inv_kt, dchi, dchi_w);
        ye += charge * *nu;
        e_ion += energy * *nu;
        if i == 0 {
            xh = first;
        }
    }
    if eos.metals == MetalIonization::Saha {
        ye += metal_ye.compose(&dv);
        e_ion += metal_e.compose(&dv);
    }
    Ionization { p_coul, u_coul, xh, ye, e_ion: e_ion * (N_A * EV), gas }
}

/// ln P_gas implied by the degeneracy η at temperature T, minus the target.
fn eta_residual<S: Real>(eta: S, t: S, mix: &Mixture, eos: &SahaEos, nu_ion: f64, ln_pgas: S) -> S {
    let ion = ionize(t, eta, mix, eos);
    let p_ions = ion.gas.n * t * K_B * nu_ion / ion.ye;
    (ion.gas.p + p_ions + ion.p_coul).ln() - ln_pgas
}

/// Degeneracy η at given P_gas and T, by safeguarded Newton in f64. The residual
/// increases monotonically with η (more electrons, and more ions per electron as
/// the gas recombines).
fn solve_eta(ln_pgas: f64, t: f64, mix: &Mixture, eos: &SahaEos) -> PhysResult<f64> {
    let nu_ion = mix.ions();
    let ye_full = mix.electrons_full();
    let (mut lo, mut hi) = (-750.0f64, f64::INFINITY);
    // Start from fully ionized electrons carrying their share of the pressure (with
    // a few cheap Newton steps on the electron gas alone where degeneracy matters).
    let p_e = ln_pgas.exp() * ye_full / (ye_full + nu_ion);
    let mut s = fermi::eta_guess(p_e, t).clamp(-700.0, 1.0e7);
    if s > -5.0 {
        for _ in 0..8 {
            let gas = fermi::electron_gas(Dual64::from_re(s).derivative(), Dual64::from(t));
            let ds = -(gas.p.re.ln() - p_e.ln()) * gas.p.re / gas.p.eps;
            s += ds.clamp(-(10.0f64).max(0.5 * s.abs()), (10.0f64).max(0.5 * s.abs()));
            if ds.abs() < 1e-3 {
                break;
            }
        }
    }
    for _ in 0..200 {
        let f = eta_residual(Dual64::from_re(s).derivative(), Dual64::from(t), mix, eos, nu_ion, Dual64::from(ln_pgas));
        if f.re.is_nan() && s < hi && eos.debye_huckel {
            // A strongly coupled, non-degenerate trial state: the (negative) Coulomb
            // pressure exceeds the thermal pressure. The root lies at larger η.
            lo = s;
            s = if hi.is_finite() { 0.5 * (s + hi) } else { s + 10.0f64.max(s.abs()) };
            continue;
        }
        if !(f.re.is_finite() && f.eps.is_finite()) {
            return Err(PhysicsError::NonFinite("eos electron degeneracy"));
        }
        // f is a difference of ln P. Convergence is quadratic, so the final Newton step
        // from |f| < 10⁻⁹ is accurate to ~10⁻¹⁸; the chord steps in `eta` polish the
        // root further and carry its derivatives.
        if f.re.abs() < 1e-9 {
            return Ok(s - f.re / f.eps);
        }
        if f.re > 0.0 {
            hi = s;
        } else {
            lo = s;
        }
        // Newton, limited to |Δη| ≤ max(10, |η|/2) and kept inside the bracket.
        let step = (-f.re / f.eps).clamp(-(10.0f64).max(0.5 * s.abs()), (10.0f64).max(0.5 * s.abs()));
        let mut s_new = s + step;
        if !s_new.is_finite() || s_new <= lo || s_new >= hi {
            s_new = if hi.is_finite() { 0.5 * (lo + hi) } else { s + 10.0f64.max(s.abs()) };
        }
        if hi - lo < 4.0 * f64::EPSILON * s.abs().max(1.0) {
            return Ok(s_new);
        }
        s = s_new;
    }
    Err(PhysicsError::Eos(format!(
        "electron degeneracy did not converge (ln Pgas={ln_pgas:.3}, T={t:.4e})"
    )))
}

/// Differentiable η: the f64 solution followed by chord iterations
/// s ← s − f(s)/f'(s₀) in `S` arithmetic (implicit function theorem). Each iteration
/// makes one more order of derivatives exact; two are needed because the
/// thermodynamic derivatives nest dual numbers (mixed second derivatives).
fn eta<S: Real>(ln_pgas: S, t: S, mix: &Mixture, eos: &SahaEos) -> PhysResult<S> {
    let nu_ion = mix.ions();
    let s0 = solve_eta(ln_pgas.re(), t.re(), mix, eos)?;
    let fs = eta_residual(Dual64::from_re(s0).derivative(), Dual64::from(t.re()), mix, eos, nu_ion, Dual64::from(ln_pgas.re()));
    let mut s = S::from(s0);
    // No derivatives to carry for plain f64 (NDERIV = 0).
    for _ in 0..<S as num_dual::DualNum>::NDERIV.min(2) {
        s -= eta_residual(s, t, mix, eos, nu_ion, ln_pgas) / fs.eps;
    }
    Ok(s)
}

fn base<S: Real>(ln_p: S, ln_t: S, mix: &Mixture, eos: &SahaEos) -> PhysResult<Base<S>> {
    if !(ln_p.re().is_finite() && ln_t.re().is_finite()) {
        return Err(PhysicsError::NonFinite("eos input"));
    }
    let t = ln_t.exp();
    let p = ln_p.exp();
    let p_rad = t.powi(4) * (A_RAD / 3.0);
    let p_gas = p - p_rad;
    if !(p_gas.re() > 0.0) {
        return Err(PhysicsError::Eos(format!(
            "radiation pressure exceeds total (P={:.3e}, T={:.3e})",
            p.re(),
            t.re()
        )));
    }
    let eta = eta(p_gas.ln(), t, mix, eos)?;
    let ion = ionize(t, eta, mix, eos);
    let nu_ion = mix.ions();
    let rho = ion.gas.n / (ion.ye * N_A);
    let u = t * (1.5 * N_A * K_B * nu_ion) + (ion.gas.u + p_rad * 3.0 + ion.u_coul) / rho + ion.e_ion;
    let h = u + p / rho;
    Ok(Base { rho, h, xh: ion.xh, mu: (ion.ye + nu_ion).recip(), eta })
}

/// Full state with derivatives taken by nesting `S` inside a dual number in (ln P, ln T).
fn state<S: Real>(ln_p: S, ln_t: S, comp: &Composition, eos: &SahaEos) -> PhysResult<EosState<S>> {
    let mix = Mixture::new(comp);
    let lp = DualSVec::<S, 2>::from_re(ln_p).derivative(0);
    let lt = DualSVec::<S, 2>::from_re(ln_t).derivative(1);
    let b = base(lp, lt, &mix, eos)?;
    let (t, p) = (ln_t.exp(), ln_p.exp());
    let rho = b.rho.re;
    let [drho_dlnp, drho_dlnt] = ad::partials(&b.rho);
    let [_, dh_dlnt] = ad::partials(&b.h);
    let delta = -drho_dlnt / rho;
    let alpha = drho_dlnp / rho;
    let cp = dh_dlnt / t;
    let nabla_ad = p * delta / (rho * t * cp);
    let st = EosState { rho, mu: b.mu.re, nabla_ad, cp, delta, alpha, h: b.h.re, x_h_ion: b.xh.re, eta: b.eta.re };
    if !(rho.re().is_finite() && nabla_ad.re().is_finite() && cp.re() > 0.0) {
        return Err(PhysicsError::NonFinite("eos"));
    }
    Ok(st)
}

impl Eos for SahaEos {
    fn state(&self, ln_p: f64, ln_t: f64, comp: &Composition) -> PhysResult<EosState> {
        state(ln_p, ln_t, comp, self)
    }

    fn state_ad(&self, ln_p: Ad, ln_t: Ad, comp: &Composition) -> PhysResult<EosState<Ad>> {
        state(ln_p, ln_t, comp, self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad::seed;
    use proptest::prelude::*;

    fn comp() -> Composition {
        Composition::scaled_solar(0.7, 0.02, 0.0)
    }

    /// ln P for a fully ionized ideal gas + radiation at (ρ, T): a convenient way to
    /// pick pressures in the solar (ρ, T) domain.
    fn ln_p_ionized(rho: f64, t: f64, c: &Composition) -> f64 {
        let mix = Mixture::new(c);
        let nu = mix.ions() + mix.electrons_full();
        (rho * N_A * K_B * t * nu + A_RAD * t.powi(4) / 3.0).ln()
    }

    #[test]
    fn fully_ionized_limit() {
        // Hot, moderately dense: a fully ionized ideal gas plus radiation (at ρ = 1 the
        // electrons have η ≈ −5.7 and degeneracy corrections are ~5×10⁻⁴).
        let c = comp();
        let (t, rho) = (1.0e7_f64, 1.0_f64);
        let ideal = SahaEos { debye_huckel: false, ..Default::default() };
        let st = ideal.state(ln_p_ionized(rho, t, &c), t.ln(), &c).unwrap();
        assert!((st.rho / rho - 1.0).abs() < 1e-3, "rho = {}", st.rho);
        // ∇_ad of gas + radiation with β = P_gas/P: (1 + y)/(5/2 + 4y), y = (1−β)(4+β)/β².
        let p_rad = A_RAD * t.powi(4) / 3.0;
        let beta = 1.0 - p_rad / ln_p_ionized(rho, t, &c).exp();
        let y = (1.0 - beta) * (4.0 + beta) / (beta * beta);
        let nabla = (1.0 + y) / (2.5 + 4.0 * y);
        assert!((st.nabla_ad - nabla).abs() < 1e-3, "nabla_ad = {} vs {nabla}", st.nabla_ad);
        assert!(st.x_h_ion > 0.999);

        // Debye–Hückel: P_C/P = k_D³/(24π n) with k_D² = 4π e² (n_e + Σ n_j Z_j²)/kT and
        // n = n_e + n_ions, so ρ rises by about −P_C/P at fixed P and T.
        let dh = SahaEos::default().state(ln_p_ionized(rho, t, &c), t.ln(), &c).unwrap();
        let mix = Mixture::new(&c);
        let n_e = rho * N_A * (mix.electrons_full());
        let n = rho * N_A * (mix.electrons_full() + mix.ions());
        let k_d = (4.0 * PI * E2 * n_e * (1.0 + mix.z_eff()) / (K_B * t)).sqrt();
        let pc_over_p = k_d.powi(3) / (24.0 * PI * n);
        assert!((dh.rho / st.rho - 1.0 - pc_over_p).abs() < 0.1 * pc_over_p, "rho ratio {} vs {}", dh.rho / st.rho, 1.0 + pc_over_p);
    }

    /// Pure ⁴He.
    fn helium() -> Composition {
        let mut c = Composition::scaled_solar(0.0, 0.0, 0.0);
        c.x = [0.0; crate::composition::NSPEC];
        c.x[crate::composition::Species::He4 as usize] = 1.0;
        c.x_other = 0.0;
        c
    }

    /// Chandrasekhar's T = 0 electron pressure at density ρ for μ_e = 2 (fully
    /// ionized He or C/O), plus the ideal ion pressure at T.
    fn ln_p_cold_degenerate(rho: f64, t: f64, mu_ion: f64) -> f64 {
        let lam = H_PLANCK / (M_E * C_LIGHT);
        let n_e = rho * N_A / 2.0;
        let x = lam * (3.0 * n_e / (8.0 * PI)).cbrt();
        let mc2 = M_E * C_LIGHT * C_LIGHT;
        let p_e = PI * mc2 / (3.0 * lam.powi(3)) * (x * (2.0 * x * x - 3.0) * (1.0 + x * x).sqrt() + 3.0 * x.asinh());
        (p_e + rho * N_A * K_B * t / mu_ion + A_RAD * t.powi(4) / 3.0).ln()
    }

    /// Coulomb pressure of the ion one-component plasma (charge Z, mass A) in a rigid
    /// electron background: n_i kT u(Γ)/3, Γ = Z² e²/(a_i kT).
    fn ocp_pressure(rho: f64, t: f64, z: f64, a: f64) -> f64 {
        let n_i = rho * N_A / a;
        let a_i = (3.0 / (4.0 * PI * n_i)).cbrt();
        let gamma = z * z * E2 / (a_i * K_B * t);
        n_i * K_B * t * ocp_free_energy(gamma).1 / 3.0
    }

    /// ln P of cold degenerate electrons, ideal ions and their Coulomb pressure.
    fn ln_p_cold_degenerate_coulomb(rho: f64, t: f64, z: f64, a: f64) -> f64 {
        (ln_p_cold_degenerate(rho, t, a).exp() + ocp_pressure(rho, t, z, a)).ln()
    }

    #[test]
    fn degenerate_helium() {
        // A helium white-dwarf-like core: ρ = 10⁶ g cm⁻³, T = 10⁷ K (η ≈ 40). The
        // electrons carry almost all the pressure, nearly independent of T: ρ is the
        // cold-degenerate value with ideal ions and the ion-plasma Coulomb pressure
        // (−0.8% here) to within the thermal correction (~(π²/η²) ≈ 0.3% of P_e), and
        // δ = −(∂ln ρ/∂ln T)_P is small.
        let c = helium();
        let (rho, t) = (1.0e6f64, 1.0e7f64);
        let st = SahaEos::default().state(ln_p_cold_degenerate_coulomb(rho, t, 2.0, 4.002_602), t.ln(), &c).unwrap();
        assert!(st.eta > 20.0, "eta = {}", st.eta);
        assert!((st.rho / rho - 1.0).abs() < 5e-3, "rho = {:e}", st.rho);
        assert!(st.delta > 0.0 && st.delta < 0.05, "delta = {}", st.delta);
        // Fully (pressure-)ionized: μ = 4/3.
        assert!((st.mu - 4.002_602 / 3.0).abs() < 1e-6, "mu = {}", st.mu);
    }

    #[test]
    fn coulomb_energy_limits() {
        // Weak coupling: Debye–Hückel, u = −(√3/2) Γ^{3/2}.
        for g in [1e-6f64, 1e-4] {
            let dh = -(3.0f64.sqrt()) / 2.0 * g.powf(1.5);
            assert!((ocp_free_energy(g).1 / dh - 1.0).abs() < 2e-2 * (g / 1e-4).sqrt(), "Γ = {g}");
        }
        // Strong coupling: u/Γ → −0.905, and the energy u·kT ∝ uΓ⁻¹ hardly depends on
        // T: d(u/Γ)/d ln Γ is small compared with u/Γ.
        let g = 1.0e3f64;
        assert!((ocp_free_energy(g).1 / g + 0.9052).abs() < 0.03);
        // f and u = Γ df/dΓ agree, across the switch to the series.
        for g in [1e-4f64, 9.9e-4, 1.01e-3, 0.1, 10.0] {
            let (fp, fm) = (ocp_free_energy(g * 1.001).0, ocp_free_energy(g / 1.001).0);
            let u_fd = (fp - fm) / (2.0 * 1.001f64.ln());
            assert!((u_fd / ocp_free_energy(g).1 - 1.0).abs() < 1e-4, "Γ = {g}: {u_fd} vs {}", ocp_free_energy(g).1);
        }
        let slope = (ocp_free_energy(1.01 * g).1 / (1.01 * g) - ocp_free_energy(g).1 / g) / 0.01f64.ln_1p();
        assert!(slope.abs() < 0.03, "slope {slope}");
        assert!(ocp_free_energy(1.0f64).1 < 0.0);
    }

    #[test]
    fn carbon_oxygen_white_dwarf_heat_capacity() {
        // A cooling C/O white-dwarf core (ρ = 2×10⁶, T = 7×10⁶ K): a Coulomb liquid
        // (Γ ≈ 80). The heat capacity at constant volume is that of the ion plasma,
        // 3k/2 + (u − Γ du/dΓ) k per ion, nearly twice the ideal-gas value, plus a few
        // per cent from the degenerate electrons.
        let mut c = helium();
        c.x = [0.0; crate::composition::NSPEC];
        c.x[crate::composition::Species::C12 as usize] = 0.5;
        c.x[crate::composition::Species::O16 as usize] = 0.5;
        let (rho, t) = (2.0e6f64, 7.0e6f64);
        let eos = SahaEos::default();
        let mut lp = ln_p_cold_degenerate(rho, t, 13.7);
        for _ in 0..20 {
            let st = eos.state(lp, t.ln(), &c).unwrap();
            lp -= (st.rho / rho).ln() / st.alpha;
        }
        let st = eos.state(lp, t.ln(), &c).unwrap();
        assert!((st.rho / rho - 1.0).abs() < 1e-8);
        let cv = st.cp - lp.exp() / (st.rho * t) * st.delta * st.delta / st.alpha;
        let abar = 1.0 / (0.5 / 12.0 + 0.5 / 15.994_915);
        let cv_ion = 1.5 * N_A * K_B / abar;
        let n_i = rho * N_A / abar;
        let z53 = 0.5 * (6.0f64.powf(5.0 / 3.0) / 12.0 + 8.0f64.powf(5.0 / 3.0) / 15.994_915) * abar;
        let r_e = (3.0 / (4.0 * PI * n_i * 7.0)).cbrt();
        let gamma = z53 * E2 / (r_e * K_B * t);
        let (u, up) = (ocp_free_energy(gamma).1, ocp_free_energy(gamma * 1.001).1);
        let cv_coul = u - (up - u) / 1.001f64.ln();
        let expected = 1.0 + cv_coul / 1.5;
        assert!(expected > 1.8, "Γ = {gamma}: expected {expected}");
        let ratio = cv / cv_ion;
        assert!(ratio > expected && ratio < expected + 0.12, "c_V / c_V,ion = {ratio}, OCP {expected}");
    }

    #[test]
    fn cold_carbon_and_oxygen_are_pressure_ionized() {
        // At ρ ≥ 10⁵ g cm⁻³ the K-shell orbits (a₀/Z) exceed the electron spacing,
        // so no bound state survives, however strong the degeneracy (here η ~ 10³–10⁵,
        // where the Saha factor e^{−η} alone would force recombination).
        for (s, a) in [(crate::composition::Species::C12, 12.0f64), (crate::composition::Species::O16, 15.994_915)] {
            let mut c = helium();
            c.x = [0.0; crate::composition::NSPEC];
            c.x[s as usize] = 1.0;
            let z = a.round() / 2.0;
            for (rho, t) in [(1.0e5f64, 3.0e5f64), (1.0e7, 1.0e5), (1.0e9, 1.0e6)] {
                let st = SahaEos::default().state(ln_p_cold_degenerate_coulomb(rho, t, z, a), t.ln(), &c).unwrap();
                assert!((st.mu / (a / (z + 1.0)) - 1.0).abs() < 1e-4, "Z = {z}, rho = {rho:e}, T = {t:e}: mu = {}", st.mu);
                assert!((st.rho / rho - 1.0).abs() < 1e-3, "Z = {z}, rho = {rho:e}: rho = {:e}", st.rho);
            }
        }
    }

    #[test]
    fn degenerate_derivatives_and_consistency() {
        // From mildly to strongly (and mildly relativistically) degenerate helium.
        let c = helium();
        for (rho, t) in [(1.0e3, 1.0e7), (1.0e5, 3.0e7), (1.0e6, 1.0e7), (3.0e7, 1.0e8), (1.0e6, 1.0e6)] {
            let e = derivative_errors_at(SahaEos::default(), &c, ln_p_cold_degenerate(rho, t, 4.0), t.ln());
            assert!(e[0] < 1e-5 && e[1] < 1e-5 && e[2] < 1e-5, "rho {rho:e}, T {t:e}: δ, α, c_P errors {e:?}");
            assert!(e[3] < 1e-4, "rho {rho:e}, T {t:e}: ∇_ad gradient error {:e}", e[3]);
            assert!(e[4] < 1e-7, "rho {rho:e}, T {t:e}: consistency error {:e}", e[4]);
        }
    }

    #[test]
    fn textbook_saha_for_hydrogen() {
        // Pure H, low density, no Debye–Hückel: n_e n_p / n_H⁰ = (2π m_e kT/h²)^{3/2}
        // e^{−χ/kT} (the spin factor 2 cancels against g(H⁰) = 2). Catches errors in
        // how the Saha equations are written in terms of η.
        let mut c = Composition::scaled_solar(1.0, 0.0, 0.0);
        c.x = [0.0; crate::composition::NSPEC];
        c.x[crate::composition::Species::H1 as usize] = 1.0;
        c.x_other = 0.0;
        let eos = SahaEos { debye_huckel: false, ..Default::default() };
        for (t, p) in [(9.0e3f64, 1.0e2f64), (1.0e4, 1.0e3), (1.2e4, 1.0e4)] {
            let st = eos.state((p + A_RAD * t.powi(4) / 3.0).ln(), t.ln(), &c).unwrap();
            let x = st.x_h_ion;
            assert!(x > 0.01 && x < 0.99, "x = {x}");
            let n_h = st.rho * N_A / 1.007_825;
            let lhs = x * x * n_h / (1.0 - x);
            // With the ion-sphere lowering Δχ = e²/r_e of the ionization potential.
            let r_e = (3.0 / (4.0 * PI * x * n_h)).cbrt();
            let chi = 13.598_434 * EV - E2 / r_e;
            let rhs = (2.0 * PI * M_E * K_B * t / (H_PLANCK * H_PLANCK)).powf(1.5) * (-chi / (K_B * t)).exp();
            // Up to the relativistic correction to n_e, ~(15/8) kT/m_e c² ≈ 3×10⁻⁶.
            assert!((lhs / rhs - 1.0).abs() < 1e-5, "T = {t}: {lhs:e} vs {rhs:e}");
        }
    }

    #[test]
    fn neutral_limit() {
        // Cool photospheric gas: H and He neutral, few free electrons (from Na, Ca, …).
        let c = comp();
        let (t, p) = (3000.0f64, 1.0e4f64);
        let st = SahaEos::default().state(p.ln(), t.ln(), &c).unwrap();
        let mu = 1.0 / Mixture::new(&c).ions();
        assert!(st.x_h_ion < 1e-6, "x_h_ion = {}", st.x_h_ion);
        assert!((st.mu / mu - 1.0).abs() < 1e-3, "mu = {} vs {mu}", st.mu);
        assert!((st.nabla_ad - 0.4).abs() < 1e-3, "nabla_ad = {}", st.nabla_ad);
    }

    #[test]
    fn radiation_dominated_limit() {
        // β = P_gas/P → 0 gives ∇_ad → 1/4.
        let c = comp();
        let t = 1.0e8f64;
        let p_rad = A_RAD * t.powi(4) / 3.0;
        let st = SahaEos::default().state((p_rad * 1.0001).ln(), t.ln(), &c).unwrap();
        assert!((st.nabla_ad - 0.25).abs() < 1e-3, "nabla_ad = {}", st.nabla_ad);
    }

    #[test]
    fn hydrogen_ionization_zone_lowers_nabla_ad() {
        let c = comp();
        let t = 1.0e4f64;
        let st = SahaEos::default().state(ln_p_ionized(1e-7, t, &c), t.ln(), &c).unwrap();
        assert!(st.x_h_ion > 0.05 && st.x_h_ion < 0.95, "x_h_ion = {}", st.x_h_ion);
        assert!(st.nabla_ad < 0.15, "nabla_ad = {}", st.nabla_ad);
    }

    /// Relative errors of the thermodynamic derivatives at one (log ρ, log T), against
    /// centred differences: [δ, α, c_P, ∇_ad gradient, consistency].
    fn derivative_errors(log_rho: f64, log_t: f64) -> [f64; 5] {
        derivative_errors_with(SahaEos::default(), log_rho, log_t)
    }

    fn derivative_errors_with(eos: SahaEos, log_rho: f64, log_t: f64) -> [f64; 5] {
        let c = comp();
        let (rho, t) = (10f64.powf(log_rho), 10f64.powf(log_t));
        derivative_errors_at(eos, &c, ln_p_ionized(rho, t, &c), t.ln())
    }

    /// As `derivative_errors`, at given (ln P, ln T) and composition.
    fn derivative_errors_at(eos: SahaEos, c: &Composition, lp: f64, lt: f64) -> [f64; 5] {
        let t = lt.exp();
        let st = eos.state(lp, lt, c).unwrap();
        let h = 1e-5;
        let at = |dp: f64, dt: f64| eos.state(lp + dp, lt + dt, c).unwrap();
        let (tp, tm, pp, pm) = (at(0.0, h), at(0.0, -h), at(h, 0.0), at(-h, 0.0));
        let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-30);
        let delta_fd = -(tp.rho.ln() - tm.rho.ln()) / (2.0 * h);
        let alpha_fd = (pp.rho.ln() - pm.rho.ln()) / (2.0 * h);
        let cp_fd = (tp.h - tm.h) / (2.0 * h) / t;
        // Exact derivatives of ∇_ad (second derivatives of ρ and h) from AD.
        let sad = eos.state_ad(seed(lp, 1), seed(lt, 2), c).unwrap();
        let g = crate::ad::grad(&sad.nabla_ad);
        let gfd = [(pp.nabla_ad - pm.nabla_ad) / (2.0 * h), (tp.nabla_ad - tm.nabla_ad) / (2.0 * h)];
        let grad_err = (g[1] - gfd[0]).abs().max((g[2] - gfd[1]).abs()) / st.nabla_ad;
        // Maxwell relation: (∂h/∂ln P)_T = P (1 − δ)/ρ.
        let dh_dlnp = (pp.h - pm.h) / (2.0 * h);
        let p_over_rho = lp.exp() / st.rho;
        let consistency = (dh_dlnp - p_over_rho * (1.0 - st.delta)).abs() / p_over_rho;
        [rel(st.delta, delta_fd), rel(st.alpha, alpha_fd), rel(st.cp, cp_fd), grad_err, consistency]
    }

    #[test]
    #[ignore = "diagnostic: prints the EOS consistency error over (log T, log R = log ρ − 3 log T₆)"]
    fn consistency_map() {
        for debye_huckel in [false, true] {
            println!("debye_huckel = {debye_huckel}");
            let eos = SahaEos { debye_huckel, ..Default::default() };
            for log_t in [3.6, 3.8, 4.0, 4.2, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.2] {
                let row: Vec<String> = [-6.0, -5.0, -4.0, -3.0, -2.0, -1.0]
                    .iter()
                    .map(|&lr| format!("{:9.1e}", derivative_errors_with(eos, lr + 3.0 * (log_t - 6.0), log_t)[4]))
                    .collect();
                println!("log T {log_t:4.1}: {}", row.join(" "));
            }
        }
    }

    #[test]
    fn thermodynamically_consistent_when_neutral() {
        // Without (partial) ionization the EOS derives from a free energy. Elsewhere
        // some ionization stage of some element is always active, and so is the ad hoc
        // pressure ionization (see below).
        for lr in [-5.0, -3.0, -1.0] {
            let e = derivative_errors(lr + 3.0 * (3.6 - 6.0), 3.6)[4];
            assert!(e < 1e-6, "consistency error {e:e} at log T = 3.6, log R = {lr}");
        }
    }

    #[test]
    fn pressure_ionization_inconsistency_is_bounded() {
        // The ad hoc pressure-ionization terms are not derived from a free energy; keep
        // their thermodynamic inconsistency at the level measured when they were added.
        for debye_huckel in [false, true] {
            let eos = SahaEos { debye_huckel, ..Default::default() };
            let mut worst: f64 = 0.0;
            for lt in [3.8, 4.0, 4.2, 4.5, 5.0, 6.0, 6.5] {
                for lr in [-5.0, -4.0, -3.0, -2.0, -1.0] {
                    worst = worst.max(derivative_errors_with(eos, lr + 3.0 * (lt - 6.0), lt)[4]);
                }
            }
            let bound = if debye_huckel { 6e-3 } else { 0.04 };
            assert!(worst < bound, "debye_huckel = {debye_huckel}: worst consistency error {worst:e}");
        }
    }

    #[test]
    fn debye_huckel_is_consistent_in_the_hydrogen_ionization_zone() {
        // Lowering and Coulomb pressure come from one free energy (only the occupation
        // probabilities, negligible here, do not); the ion-sphere variant is off by ~1%.
        for lt in [3.8, 3.9, 4.0, 4.1, 4.2] {
            for lr in [-5.0, -4.0, -3.0, -2.0, -1.0] {
                let e = derivative_errors(lr + 3.0 * (lt - 6.0), lt)[4];
                assert!(e < 1e-5, "consistency error {e:e} at log T = {lt}, log R = {lr}");
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(200))]

        /// Exact (AD) derivatives agree with finite differences across the domain.
        #[test]
        fn derivatives_match_finite_differences(log_t in 3.6f64..7.3, log_r in -6.0f64..-1.0) {
            let log_rho = log_r + 3.0 * (log_t - 6.0);
            let e = derivative_errors(log_rho, log_t);
            prop_assert!(e[0] < 1e-6 && e[1] < 1e-6 && e[2] < 1e-6, "δ, α, c_P errors {:?}", e);
            prop_assert!(e[3] < 1e-5, "∇_ad gradient error {:e}", e[3]);
        }

        /// The same in degenerate helium, from η ≈ 0 to strongly degenerate and mildly
        /// relativistic electrons (ρ up to 10⁸ g cm⁻³).
        #[test]
        fn degenerate_derivatives_match_finite_differences(log_rho in 2.0f64..8.0, log_t in 6.0f64..8.7) {
            let (rho, t) = (10f64.powf(log_rho), 10f64.powf(log_t));
            let e = derivative_errors_at(SahaEos::default(), &helium(), ln_p_cold_degenerate(rho, t, 4.0), t.ln());
            prop_assert!(e[0] < 1e-5 && e[1] < 1e-5 && e[2] < 1e-5, "δ, α, c_P errors {:?}", e);
            prop_assert!(e[3] < 1e-4, "∇_ad gradient error {:e}", e[3]);
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::ad::seed;

    #[test]
    #[ignore = "timing"]
    fn eos_timing() {
        let c = Composition::scaled_solar(0.7, 0.02, 0.0);
        for metals in [MetalIonization::Full, MetalIonization::Saha] {
            let eos = SahaEos { metals, ..Default::default() };
            for (lt, lp) in [(3.8, 5.0), (4.0, 5.6), (5.0, 9.0), (7.2, 17.3)] {
                let (lt, lp) = (lt * std::f64::consts::LN_10, lp * std::f64::consts::LN_10);
                let n = 20000;
                let t0 = std::time::Instant::now();
                for i in 0..n {
                    std::hint::black_box(eos.state(lp + 1e-9 * i as f64, lt, &c).unwrap());
                }
                let f = t0.elapsed().as_secs_f64() / n as f64 * 1e6;
                let t0 = std::time::Instant::now();
                for i in 0..n {
                    std::hint::black_box(eos.state_ad(seed(lp + 1e-9 * i as f64, 1), seed(lt, 2), &c).unwrap());
                }
                let a = t0.elapsed().as_secs_f64() / n as f64 * 1e6;
                println!("{metals:?} logT={:.1}: f64 {f:.1} us, ad {a:.1} us", lt / std::f64::consts::LN_10);
            }
        }
    }
}


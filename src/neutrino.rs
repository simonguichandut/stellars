//! Thermal neutrino losses: pair annihilation, plasmon decay, photoneutrino and
//! bremsstrahlung processes, from the fits of Itoh et al. (1996, ApJS 102, 411), in
//! the form of Timmes' `sneut5` as used by MESA. Recombination neutrinos are omitted
//! (a small contribution).
//!
//! All rates are evaluated generically in `S`, so derivatives come from automatic
//! differentiation. As in MESA, losses vanish below T = 10⁷ K and are switched on
//! smoothly (cosine ramp in log T) up to 10^{7.5} K.

use std::f64::consts::PI;

use crate::ad::Real;

const LOG_T_MIN: f64 = 7.0;
const LOG_T_RAMP: f64 = 7.5;

/// sin²θ_W and the number of neutrino flavours.
const SIN2_THETA_W: f64 = 0.2229;
const N_FLAVOURS: f64 = 3.0;
const CV: f64 = 0.5 + 2.0 * SIN2_THETA_W;
const CVP: f64 = 1.0 - CV;
const CA: f64 = 0.5;
const CAP: f64 = 1.0 - CA;
const TFAC0: f64 = CV * CV + (N_FLAVOURS - 1.0) * CVP * CVP;
const TFAC1: f64 = CV * CV + CA * CA + (N_FLAVOURS - 1.0) * (CVP * CVP + CAP * CAP);
const TFAC2: f64 = CV * CV - CA * CA + (N_FLAVOURS - 1.0) * (CVP * CVP - CAP * CAP);
const TFAC3: f64 = TFAC2 / TFAC1;
const TFAC4: f64 = 0.5 * TFAC1;
const TFAC5: f64 = 0.5 * TFAC2;

/// Specific losses by process [erg g⁻¹ s⁻¹].
#[derive(Debug, Clone, Copy)]
pub struct Losses<S> {
    pub pair: S,
    pub plasma: S,
    pub photo: S,
    pub brems: S,
}

impl<S: Real> Losses<S> {
    pub fn total(&self) -> S {
        self.pair + self.plasma + self.photo + self.brems
    }
}

/// Common variables: λ = kT/m_e c², ξ = (ρY_e/10⁹)^{1/3}/λ.
struct Vars<S> {
    t: S,
    log_t: S,
    rho: S,
    ye: f64,
    zbar: f64,
    abar: f64,
    rm: S,
    xl: S,
    zeta: S,
}

/// Thermal neutrino losses at density ρ, temperature T, for a fully ionized mixture
/// with mean mass number Ā and mean charge Z̄.
pub fn losses<S: Real>(rho: S, t: S, abar: f64, zbar: f64) -> Losses<S> {
    let zero = S::from(0.0);
    let log_t = t.log10();
    if log_t.re() <= LOG_T_MIN {
        return Losses { pair: zero, plasma: zero, photo: zero, brems: zero };
    }
    let ye = zbar / abar;
    let rm = rho * ye;
    let xl = t * (1.0e-9 / 5.9302);
    let zeta = (rm * 1.0e-9).cbrt() / xl;
    let v = Vars { t, log_t, rho, ye, zbar, abar, rm, xl, zeta };
    // Per unit volume → per unit mass, with the low-temperature ramp.
    let f = if log_t.re() < LOG_T_RAMP {
        -(((log_t - LOG_T_MIN) * (PI / (LOG_T_RAMP - LOG_T_MIN))).cos()) * 0.5 + 0.5
    } else {
        S::from(1.0)
    } / rho;
    Losses { pair: pair(&v) * f, plasma: plasma(&v) * f, photo: photo(&v) * f, brems: brems(&v) * f }
}

/// e⁺e⁻ → νν̄ (Itoh et al. eqs. 2.5–2.8).
fn pair<S: Real>(v: &Vars<S>) -> S {
    let (xl, zeta) = (v.xl, v.zeta);
    let (xl2, xlm1) = (xl * xl, xl.recip());
    let gl = xl2 * (-13.04) + xl2 * xl2 * 133.5 + xl2.powi(3) * 1534.0 + xl2.powi(4) * 918.6 + 1.0;
    let high = v.t.re() >= 1.0e10;
    let a1 = zeta * 2.084e20 + zeta * zeta * 1.872e21 + 6.002e19;
    let b1 = (zeta * if high { -4.9924 } else { -5.5924 }).exp();
    let xnum = a1 * b1;
    let a1 = if high {
        xlm1 * 1.2383 - xlm1.powi(2) * 8.141e-1
    } else {
        xlm1 * 9.383e-1 - xlm1.powi(2) * 4.141e-1 + xlm1.powi(3) * 5.829e-2
    };
    let fpair = xnum / (zeta.powi(3) + a1);
    let xnum = (xl2 * 10.748 + xl.sqrt() * 0.3967 + 1.005).recip();
    let c = (xl.powi(3) * 7.692e7 + xl.sqrt() * 9.715e6).recip();
    let qpair = xnum * (v.rm * c + 1.0).powf(-0.3);
    let s = (xlm1 * -2.0).exp() * fpair * gl;
    (qpair * TFAC3 + 1.0) * TFAC4 * s
}

/// γ_plasmon → νν̄ (eqs. 4.1–4.11).
fn plasma<S: Real>(v: &Vars<S>) -> S {
    let a2 = (v.rm * 1.019e-6).powf(2.0 / 3.0);
    let gl2 = v.rm * 1.1095e11 / (v.t * v.t * (a2 + 1.0).sqrt());
    let gl = gl2.sqrt();
    let gl12 = gl.sqrt();
    let gl32 = gl * gl12;
    let gl72 = gl2 * gl32;
    let gl6 = gl2.powi(3);
    let ft = gl12 * 0.6 + gl * 0.51 + gl32 * 1.25 + 2.4;
    let fl = (gl2 * 8.6 + gl72 * 1.35) / (gl * -17.0 + gl2 + 225.0);
    let cc = (v.rm * 2.0).log10();
    let xnum = (cc - v.log_t * 3.0 + 17.5) * (1.0 / 6.0);
    let xden = (cc + v.log_t * 3.0 - 24.5) * (1.0 / 6.0);
    let fxy = if xnum.re().abs() > 0.7 || xden.re() < 0.0 {
        S::from(1.0)
    } else {
        let a1 = xnum * -1.25 - (xnum * 4.5).sin() * 0.35 + 0.39;
        let b1 = (-((xnum * 4.5 + 0.9).powi(2))).exp() * 0.3;
        let c = xden - 1.6 + xnum * 1.25;
        let c = if c.re() > 0.0 { S::from(0.0) } else { c };
        let a3 = c / (xnum * -0.25 + 0.57);
        (a1 - b1) * (-(a3 * a3)).exp() + 1.05
    };
    (ft + fl) * fxy * (-gl).exp() * gl6 * v.xl.powi(9) * (TFAC0 * 3.0e21)
}

/// Photoneutrino coefficients (Itoh et al. table 2) for one temperature range:
/// (c₀ⱼ, c₁ⱼ, c₂ⱼ for j = 0…6; d₀ⱼ, d₁ⱼ, d₂ⱼ for j = 1…5).
struct PhotoCoeffs {
    c: [[f64; 7]; 3],
    d: [[f64; 5]; 3],
}

const PHOTO_7: PhotoCoeffs = PhotoCoeffs {
    c: [
        [1.008e11, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [8.156e10, 9.728e8, -3.806e9, -4.384e9, -5.774e9, -5.249e9, -5.153e9],
        [1.067e11, -9.782e9, -7.193e9, -6.936e9, -6.893e9, -7.041e9, -7.193e9],
    ],
    d: [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.879e10, -9.667e9, -5.602e9, -3.370e9, -1.825e9],
        [-2.919e10, -1.185e10, -7.270e9, -4.222e9, -1.560e9],
    ],
};
const PHOTO_8: PhotoCoeffs = PhotoCoeffs {
    c: [
        [9.889e10, -4.524e8, -6.088e6, 4.269e7, 5.172e7, 4.910e7, 4.388e7],
        [1.813e11, -7.556e9, -3.304e9, -1.031e9, -1.764e9, -1.851e9, -1.928e9],
        [9.750e10, 3.484e10, 5.199e9, -1.695e9, -2.865e9, -3.395e9, -3.418e9],
    ],
    d: [
        [-1.135e8, 1.256e8, 5.149e7, 3.436e7, 1.005e7],
        [1.652e9, -3.119e9, -1.839e9, -1.458e9, -8.956e8],
        [-1.548e10, -9.338e9, -5.899e9, -3.035e9, -1.598e9],
    ],
};
const PHOTO_9: PhotoCoeffs = PhotoCoeffs {
    c: [
        [9.581e10, 4.107e8, 2.305e8, 2.236e8, 1.580e8, 2.165e8, 1.721e8],
        [1.459e12, 1.314e11, -1.169e11, -1.765e11, -1.867e11, -1.983e11, -1.896e11],
        [2.424e11, -3.669e9, -8.691e9, -7.967e9, -7.932e9, -7.987e9, -8.333e9],
    ],
    d: [
        [4.724e8, 2.976e8, 2.242e8, 7.937e7, 4.859e7],
        [-7.094e11, -3.697e11, -2.189e11, -1.273e11, -5.705e10],
        [-2.254e10, -1.551e10, -7.793e9, -4.489e9, -2.185e9],
    ],
};

/// eγ → eνν̄ (eqs. 3.2–3.8).
fn photo<S: Real>(v: &Vars<S>) -> S {
    let t = v.t.re();
    if t <= 1.0e7 {
        return S::from(0.0);
    }
    let (k, tau, cc) = if t < 1.0e8 {
        let tau = v.log_t - 7.0;
        (&PHOTO_7, tau, tau + 0.5654)
    } else if t < 1.0e9 {
        (&PHOTO_8, v.log_t - 8.0, S::from(1.5654))
    } else {
        (&PHOTO_9, v.log_t - 9.0, S::from(1.5654))
    };
    let (fac1, fac2) = (5.0 * PI / 3.0, 10.0 * PI);
    let a: [S; 3] = std::array::from_fn(|i| {
        let mut s = S::from(0.5 * k.c[i][0]) + (tau * fac2).cos() * (0.5 * k.c[i][6]);
        for j in 1..=5 {
            let arg = tau * (fac1 * j as f64);
            s += arg.cos() * k.c[i][j] + arg.sin() * k.d[i][j - 1];
        }
        s
    });
    let (zeta, xlm1) = (v.zeta, v.xl.recip());
    let xnum = (a[0] + a[1] * zeta + a[2] * zeta * zeta) * (-(cc * zeta)).exp();
    let xden = zeta.powi(3) + xlm1 * 6.290e-3 + xlm1.powi(2) * 7.483e-3 + xlm1.powi(3) * 3.061e-4;
    let fphot = xnum / xden;
    let xl = v.xl;
    let xnum = (xl * 2.045 + 1.0).powf(-2.066) * 0.666;
    let dum = xl * 1.875e8 + xl.powi(2) * 1.653e8 + xl.powi(3) * 8.499e8 - xl.powi(4) * 1.604e8;
    let qphot = xnum / (v.rm / dum + 1.0);
    let s = (-(qphot * TFAC3) + 1.0) * TFAC4 * v.rm * xl.powi(5) * fphot;
    if s.re() <= 0.0 { S::from(0.0) } else { s }
}

/// e(Z,A) → e(Z,A)νν̄, blending the weakly degenerate (eqs. 5.1–5.9) and liquid-metal
/// (eqs. 5.16–5.26) fits between T = 0.05 and 0.3 T_F.
fn brems<S: Real>(v: &Vars<S>) -> S {
    let u = (v.rho * 1.0e-6 * v.ye).powf(2.0 / 3.0);
    let t_fermi = ((u * 1.018 + 1.0).sqrt() - 1.0) * 5.9302e9;
    let ratio = (v.t / t_fermi).re();
    let (lo, hi) = (0.05, 0.3);
    if ratio >= hi {
        brems_weak_degenerate(v)
    } else if ratio <= lo {
        brems_liquid_metal(v)
    } else {
        let frac = (v.t / t_fermi - lo) / (hi - lo);
        let alpha = -(frac * PI).cos() * 0.5 + 0.5;
        alpha * brems_weak_degenerate(v) + (-alpha + 1.0) * brems_liquid_metal(v)
    }
}

fn brems_weak_degenerate<S: Real>(v: &Vars<S>) -> S {
    let t8 = v.t * 1.0e-8;
    let (t832, t8m1) = (t8 * t8.sqrt(), t8.recip());
    let eta = v.rm / (t832 * 7.05e6 + t8.powi(3) * 5.12e4);
    let etam1 = eta.recip();
    let fbrem = (t8m1.powi(2) * 6.83e4 + t8m1.powi(5) * 7.81e8 + 23.5).recip()
        + (etam1 + 1.0) * 1.26 / (etam1 * 1.47 + etam1 * etam1 * 3.29e-2 + 1.0);
    let a0 = t8m1.powi(2) * 6.7e5 + t8m1.powi(5) * 7.66e9 + 230.0;
    let xnum = (a0 * (v.rm * 1.0e-9 + 1.0)).recip();
    let c00 = t832 * 7.75e5 + t8.powf(3.85) * 247.0;
    let c01 = t8.powf(1.4) * 0.0240 + 4.07;
    let c02 = t8.powf(-0.110) * 4.59e-5;
    let gbrem = xnum + (c00 / v.rm + c01 + c02 * v.rm.powf(0.656)).recip();
    v.rho * t8.powi(6) * (0.5738 * v.zbar * v.ye) * (fbrem * TFAC4 - gbrem * TFAC5)
}

fn brems_liquid_metal<S: Real>(v: &Vars<S>) -> S {
    let t8 = v.t * 1.0e-8;
    let u = (v.rho.log10() - 3.0) * (PI / 5.0);
    // Fourier fits in u (eqs. 5.21–5.24): constant, linear, cos(ju) j=1..5, sin(ju) j=1..4.
    let series = |c0: f64, lin: f64, cs: [f64; 5], sn: [f64; 4]| {
        let mut s = S::from(c0) + u * lin;
        for j in 0..5 {
            s += (u * (j + 1) as f64).cos() * cs[j];
        }
        for j in 0..4 {
            s += (u * (j + 1) as f64).sin() * sn[j];
        }
        s
    };
    let fb = series(
        0.5 * 0.17946 + 0.34529,
        0.00945,
        [-0.05821, -0.01089, -0.01147, -0.00656, -0.00519],
        [-0.04969, -0.01584, -0.00504, -0.00281],
    );
    let ft = series(
        0.5 * 0.06781 + 0.24819,
        -0.02342,
        [-0.00944, -0.01289, -0.00589, -0.00404, -0.00330],
        [-0.02213, -0.01136, -0.00467, -0.00131],
    );
    let gb = series(
        0.5 * 0.00766 + 0.07917,
        -0.01259,
        [-0.00710, -0.00028, 0.00232, 0.00044, 0.00158],
        [0.02300, -0.01078, 0.00118, -0.00089],
    );
    let gt = series(
        -0.5 * 0.00769 + 0.05211,
        -0.00829,
        [0.00356, -0.00184, 0.00146, 0.00031, 0.00069],
        [0.01052, -0.00354, -0.00014, -0.00018],
    );
    // Inverse ion coupling parameter 1/Γ.
    let gm1 = ((v.rho * 1.0e-6 / v.abar).cbrt() * (2.275e-1 * v.zbar * v.zbar) / t8).recip();
    let gm13 = gm1.cbrt();
    let gm23 = gm13 * gm13;
    let vv = gm13 * -0.01946 + gm23 * 1.86310 - gm1 * 0.78873 - 0.05483;
    let w = gm13 * 0.06859 + gm23 * 1.74360 - gm1 * 0.74498 - 0.06711;
    let fliq = vv * fb + (-vv + 1.0) * ft;
    let gliq = w * gb + (-w + 1.0) * gt;
    v.rho * t8.powi(6) * (0.5738 * v.zbar * v.ye) * (fliq * TFAC4 - gliq * TFAC5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad::{Ad, grad, seed};
    use proptest::prelude::*;

    /// (Ā, Z̄) of pure ⁴He and ¹²C.
    const HE: (f64, f64) = (4.0, 2.0);
    const C: (f64, f64) = (12.0, 6.0);

    fn eps(rho: f64, t: f64, (a, z): (f64, f64)) -> Losses<f64> {
        losses(rho, t, a, z)
    }

    #[test]
    fn off_below_ten_million_kelvin() {
        assert_eq!(eps(1e5, 9.9e6, HE).total(), 0.0);
        assert!(eps(1e5, 2e7, HE).total() > 0.0);
    }

    #[test]
    fn dominant_process_by_regime() {
        // Degenerate red-giant core (ρ ~ 10⁵–10⁶, T ~ 10⁸): plasmon decay dominates.
        let e = eps(1e6, 8e7, HE);
        assert!(e.plasma > 3.0 * (e.pair + e.photo + e.brems), "{e:?}");
        // Hot, low density: pair annihilation dominates.
        let e = eps(1e3, 3e9, C);
        assert!(e.pair > e.plasma + e.photo + e.brems, "{e:?}");
        // Moderate density, T ~ 10⁸⁻⁹: photoneutrinos dominate.
        let e = eps(10.0, 5e8, C);
        assert!(e.photo > e.plasma && e.photo > e.brems, "{e:?}");
        // Cold dense white-dwarf core: bremsstrahlung dominates.
        let e = eps(1e8, 3e7, C);
        assert!(e.brems > e.plasma + e.pair + e.photo, "{e:?}");
    }

    #[test]
    fn magnitudes() {
        // Red-giant tip core, ρ = 10⁶, T = 8×10⁷ K (helium): ε_ν of a few erg/g/s
        // (cf. Itoh et al. fig. 9; plasma neutrinos at log ρY_e ≈ 5.7 and T₈ ≈ 0.8).
        let e = eps(1e6, 8e7, HE).total();
        assert!((0.3..30.0).contains(&e), "eps = {e}");
        // Carbon ignition conditions, ρ = 10⁵, T = 8×10⁸ K: ~10⁷ erg/g/s (pair + photo).
        let e = eps(1e5, 8e8, C).total();
        assert!((1e6..1e8).contains(&e), "eps = {e}");
    }

    #[test]
    fn plasma_limit_is_independent_of_composition_at_fixed_rho_ye() {
        let a = eps(2e6, 1e8, HE);
        let b = eps(2e6, 1e8, C);
        assert!((a.plasma / b.plasma - 1.0).abs() < 1e-12);
    }

    proptest! {
        #[test]
        fn derivatives_match_finite_differences(lrho in 0.0f64..9.0, lt in 7.6f64..9.5) {
            let (rho, t) = (10f64.powf(lrho), 10f64.powf(lt));
            let e: Ad = losses(seed(rho, 0), seed(t, 1), 12.0, 6.0).total();
            let h = 1e-6;
            let f = |dr: f64, dt: f64| losses(rho * (1.0 + dr), t * (1.0 + dt), 12.0, 6.0).total();
            let (dr, dt) = ((f(h, 0.0) - f(-h, 0.0)) / (2.0 * h), (f(0.0, h) - f(0.0, -h)) / (2.0 * h));
            let g = grad(&e);
            // The fits switch branches at T = 10⁸, 10⁹, 10¹⁰ K (photo, pair) and blend
            // brems between 0.05 and 0.3 T_F; skip points straddling a switch.
            let near = [8.0f64, 9.0].iter().any(|&b| (lt - b).abs() < 1e-5);
            if !near {
                prop_assert!((g[0] * rho - dr).abs() <= 1e-4 * dr.abs().max(e.re), "d/dln rho {} vs {}", g[0] * rho, dr);
                prop_assert!((g[1] * t - dt).abs() <= 1e-4 * dt.abs().max(e.re), "d/dln T {} vs {}", g[1] * t, dt);
            }
        }
    }
}

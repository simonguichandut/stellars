//! Local physics at a single mesh point.

use super::Physics;
use crate::ad::{self, Ad, DualNum};
use crate::composition::Composition;
use crate::constants::*;
use crate::convection::{ConvInput, ConvOutput, Tdc};
use crate::error::{PhysResult, PhysicsError};

/// Everything known about one mesh point given its structure variables.
#[derive(Debug, Clone, Copy, Default)]
pub struct PointState {
    pub lnr: f64,
    pub lnp: f64,
    pub lnt: f64,
    /// Luminosity in solar units (the solver variable).
    pub l: f64,
    pub m: f64,
    pub r: f64,
    pub p: f64,
    pub t: f64,
    pub lum: f64,
    pub rho: f64,
    pub mu: f64,
    pub x_h_ion: f64,
    /// Electron degeneracy parameter η = μ_e/kT.
    pub eta: f64,
    pub kappa: f64,
    pub nabla_ad: f64,
    pub nabla_rad: f64,
    pub nabla: f64,
    pub eps_nuc: f64,
    /// Neutrino losses of the nuclear reactions (already removed from ε_nuc).
    pub eps_nu_nuc: f64,
    /// Thermal neutrino losses (pair, plasma, photo, bremsstrahlung).
    pub eps_nu_th: f64,
    pub eps_pp: f64,
    pub eps_cno: f64,
    pub eps_he: f64,
    pub eps_grav: f64,
    /// Specific internal energy u = h − P/ρ [erg g^-1] (zero at T = 0 only for ideal gases).
    pub u: f64,
    /// Pressure scale height [cm].
    pub hp: f64,
    pub v_conv: f64,
    pub d_mix: f64,
    pub convective: bool,
}

/// The quantities entering the structure equations, as dual numbers carrying their
/// gradient with respect to this point's (ln r, ln P, ln T, L/L☉).
#[derive(Debug, Clone, Copy)]
pub struct PointAd {
    /// Enclosed mass [g] (fixed).
    pub m: f64,
    pub lnr: Ad,
    pub lnp: Ad,
    pub lnt: Ad,
    pub r: Ad,
    pub p: Ad,
    pub t: Ad,
    /// Luminosity [erg s^-1].
    pub lum: Ad,
    pub rho: Ad,
    pub kappa: Ad,
    pub nabla: Ad,
    /// ε_nuc − ε_ν,th + ε_grav [erg g^-1 s^-1].
    pub eps: Ad,
}

impl PointAd {
    /// The same values with derivatives removed.
    pub fn frozen(&self) -> Self {
        use crate::ad::freeze;
        Self {
            m: self.m,
            lnr: freeze(self.lnr),
            lnp: freeze(self.lnp),
            lnt: freeze(self.lnt),
            r: freeze(self.r),
            p: freeze(self.p),
            t: freeze(self.t),
            lum: freeze(self.lum),
            rho: freeze(self.rho),
            kappa: freeze(self.kappa),
            nabla: freeze(self.nabla),
            eps: freeze(self.eps),
        }
    }
}

/// Previous-step values used for ε_grav.
#[derive(Debug, Clone, Copy)]
pub struct OldPoint {
    pub lnp: f64,
    pub lnt: f64,
    /// Δu at the old (P, T) from the composition change since then (see `StepContext`).
    pub du_comp: f64,
    /// Convective velocity at the start of the step, for time-dependent convection.
    pub v_conv: Option<f64>,
    /// Envelope thermal damping: (minimum effective dt [s], T below which it applies).
    pub envelope_dt: Option<(f64, f64)>,
}

impl PointState {
    /// Evaluate the local physics, returning the plain state and the differentiated
    /// quantities needed by the structure equations.
    pub fn evaluate(
        phys: &Physics,
        y: [f64; 4],
        m: f64,
        comp: &Composition,
        old: Option<OldPoint>,
        dt: f64,
        force_radiative: bool,
    ) -> PhysResult<(Self, PointAd)> {
        if !y.iter().all(|v| v.is_finite()) {
            return Err(PhysicsError::NonFinite("structure variables"));
        }
        let [lnr, lnp, lnt, l]: [Ad; 4] = std::array::from_fn(|i| ad::seed(y[i], i));
        let (r, p, t) = (lnr.exp(), lnp.exp(), lnt.exp());
        let eos = phys.eos.state_ad(lnp, lnt, comp)?;
        let rho = eos.rho;
        let kappa = phys.opacity.kappa_ad(rho, t, comp);
        let net = phys.network.rates_ad(rho, t, comp);
        let eps_grav = match old {
            Some(o) if dt > 0.0 => {
                // Effective step for ε_grav: dt, or in the outer envelope at least the
                // envelope minimum, blended smoothly between T_max and T_max/2.
                let dt_eps = match o.envelope_dt {
                    Some((dt_min, t_max)) if dt_min > dt => {
                        let s = ad::clamp((lnt * (-1.0) + t_max.ln()) / std::f64::consts::LN_2, 0.0, 1.0);
                        let w = s * s * (s * (-2.0) + 3.0);
                        w * (dt_min - dt) + dt
                    }
                    _ => Ad::from(dt),
                };
                -eos.cp * t * ((lnt - o.lnt) - eos.nabla_ad * (lnp - o.lnp)) / dt_eps - o.du_comp / dt
            }
            _ => Ad::from(0.0),
        };
        let lum = l * LSUN;
        let g = (r * r).recip() * (G * m);
        let hp = p / (rho * g);
        let nabla_rad =
            kappa * lum * p / t.powi(4) * (3.0 / (16.0 * std::f64::consts::PI * A_RAD * C_LIGHT * G * m));
        let conv_in = ConvInput {
            nabla_rad,
            nabla_ad: eos.nabla_ad,
            hp,
            g,
            rho,
            t,
            cp: eos.cp,
            kappa,
            delta: eos.delta,
            tdc: match old {
                Some(OldPoint { v_conv: Some(v_old), .. }) if dt > 0.0 => Some(Tdc { v_old, dt }),
                _ => None,
            },
        };
        let conv = if force_radiative {
            let zero = Ad::from(0.0);
            ConvOutput { nabla: nabla_rad, v_conv: zero, d_mix: zero, convective: false }
        } else {
            phys.convection.solve_ad(&conv_in)
        };
        let eps_nu_th = if phys.thermal_neutrinos {
            crate::neutrino::losses(rho, t, comp.abar(), comp.zbar()).total()
        } else {
            Ad::from(0.0)
        };
        let eps_nuc = net.eps_nuc * phys.eps_nuc_factor;
        let eps = eps_nuc - eps_nu_th + eps_grav;
        let all_finite = [conv.nabla, kappa, eps, nabla_rad]
            .iter()
            .all(|x| x.re.is_finite() && ad::grad(x).iter().all(|d| d.is_finite()));
        if !all_finite {
            return Err(PhysicsError::NonFinite("point physics"));
        }
        let state = Self {
            lnr: y[0],
            lnp: y[1],
            lnt: y[2],
            l: y[3],
            m,
            r: r.re,
            p: p.re,
            t: t.re,
            lum: lum.re,
            rho: rho.re,
            mu: eos.mu.re,
            x_h_ion: eos.x_h_ion.re,
            eta: eos.eta.re,
            kappa: kappa.re,
            nabla_ad: eos.nabla_ad.re,
            nabla_rad: nabla_rad.re,
            nabla: conv.nabla.re,
            eps_nuc: eps_nuc.re,
            eps_nu_nuc: net.eps_nu.re,
            eps_nu_th: eps_nu_th.re,
            eps_pp: net.eps_pp.re,
            eps_cno: net.eps_cno.re,
            eps_he: net.eps_he.re,
            eps_grav: eps_grav.re,
            u: eos.h.re - p.re / rho.re,
            hp: hp.re,
            v_conv: conv.v_conv.re,
            d_mix: conv.d_mix.re,
            convective: conv.convective,
        };
        let pad = PointAd { m, lnr, lnp, lnt, r, p, t, lum, rho, kappa, nabla: conv.nabla, eps };
        Ok((state, pad))
    }

    /// Net energy source in the luminosity equation [erg g^-1 s^-1].
    pub fn eps_total(&self) -> f64 {
        self.eps_nuc - self.eps_nu_th + self.eps_grav
    }
}

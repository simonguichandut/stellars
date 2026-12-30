//! Outer boundary conditions at the photosphere (τ = 2/3, T = T_eff).

use crate::ad::{Ad, DualNum};
use crate::composition::Composition;
use crate::constants::{A_RAD, FOUR_PI, G, SIGMA_SB};
use crate::eos::Eos;
use crate::error::{PhysResult, PhysicsError};
use crate::opacity::Opacity;
use crate::star::PointAd;

/// Microphysics available to the boundary condition.
pub struct SurfaceContext<'a> {
    pub eos: &'a dyn Eos,
    pub opacity: &'a dyn Opacity,
    pub comp: &'a Composition,
}

pub trait Atmosphere: Send + Sync {
    /// Two residuals that vanish when the outermost point satisfies the boundary
    /// condition, differentiated with respect to its structure variables.
    fn residuals(&self, mass: f64, surf: &PointAd, ctx: &SurfaceContext) -> PhysResult<[Ad; 2]>;
}

fn luminosity_residual(s: &PointAd) -> Ad {
    let l_teff = s.r * s.r * s.t.powi(4) * (FOUR_PI * SIGMA_SB);
    s.lum / l_teff - 1.0
}

/// Eddington grey photosphere with the opacity above it taken equal to the
/// photospheric value: P = (2/3) g/κ (MESA's `simple_photosphere`).
#[derive(Debug, Default, Clone, Copy)]
pub struct EddingtonGrey;

impl Atmosphere for EddingtonGrey {
    fn residuals(&self, mass: f64, s: &PointAd, _: &SurfaceContext) -> PhysResult<[Ad; 2]> {
        let g = (s.r * s.r).recip() * (G * mass);
        let p_phot = g / s.kappa * (2.0 / 3.0);
        Ok([s.lnp - p_phot.ln(), luminosity_residual(s)])
    }
}

/// Eddington grey atmosphere, T⁴ = ¾ T_eff⁴ (τ + ⅔), with hydrostatic equilibrium
/// dP/dτ = g/κ(ρ, T) integrated from τ_top to τ = 2/3 using the actual opacity (MESA's
/// T(τ) atmospheres with varying opacity). P is the total pressure, which at τ = 0 is the
/// radiation pressure of the Eddington atmosphere, (a/3) T⁴(0); the layer above
/// τ_top = 10⁻⁴ is approximated with constant opacity (an error of ~3×10⁻⁶ in P for the
/// Sun). Without the τ = 0 radiation pressure, the gas pressure at τ_top would be
/// negative in giants with g ≲ 10 cm s⁻². Because κ (mostly H⁻) falls steeply outward,
/// the photospheric pressure is ~1.6× the simple (2/3) g/κ_phot for the Sun.
///
/// The integral uses fixed RK4 steps in ln τ and is evaluated in dual arithmetic, so
/// the boundary condition is a smooth, exactly differentiated function of T_eff and g.
#[derive(Debug, Clone, Copy)]
pub struct GreyIntegrated {
    pub tau_top: f64,
    pub steps: usize,
}

impl Default for GreyIntegrated {
    fn default() -> Self {
        Self { tau_top: 1.0e-4, steps: 32 }
    }
}

impl GreyIntegrated {
    /// Pressure at τ = 2/3 for the given T_eff and surface gravity.
    pub fn photospheric_pressure(&self, teff: Ad, g: Ad, ctx: &SurfaceContext) -> PhysResult<Ad> {
        let t4 = teff.powi(4) * 0.75;
        let ln_t = |tau: f64| (t4 * (tau + 2.0 / 3.0)).ln() * 0.25;
        let kappa = |ln_p: Ad, ln_t: Ad| -> PhysResult<Ad> {
            let rho = ctx.eos.state_ad(ln_p, ln_t, ctx.comp)?.rho;
            Ok(ctx.opacity.kappa_ad(rho, ln_t.exp(), ctx.comp))
        };
        // d ln P / d ln τ = τ g / (κ P).
        let rhs = |x: f64, ln_p: Ad| -> PhysResult<Ad> {
            let tau = x.exp();
            Ok(g * tau / (kappa(ln_p, ln_t(tau))? * ln_p.exp()))
        };
        // Top: P = (a/3) T⁴(0) + g τ/κ (constant opacity above τ_top), by fixed-point
        // iteration starting from a low opacity (high pressure) so that P_gas > 0. The
        // gas pressure P − (a/3) T⁴(τ_top) = τ_top (g/κ − a T_eff⁴/4) is positive below
        // the Eddington limit.
        let p_rad0 = t4 * (2.0 / 3.0) * (A_RAD / 3.0);
        let mut ln_p = (g * self.tau_top / 1.0e-3 + p_rad0).ln();
        for _ in 0..40 {
            let next = (g * self.tau_top / kappa(ln_p, ln_t(self.tau_top))? + p_rad0).ln();
            let done = (next.re - ln_p.re).abs() < 1e-12;
            ln_p = next;
            if done {
                break;
            }
        }
        let (a, b) = (self.tau_top.ln(), (2.0f64 / 3.0).ln());
        let h = (b - a) / self.steps as f64;
        for i in 0..self.steps {
            let x = a + h * i as f64;
            let k1 = rhs(x, ln_p)?;
            let k2 = rhs(x + 0.5 * h, ln_p + k1 * (0.5 * h))?;
            let k3 = rhs(x + 0.5 * h, ln_p + k2 * (0.5 * h))?;
            let k4 = rhs(x + h, ln_p + k3 * h)?;
            ln_p += (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (h / 6.0);
        }
        if !ln_p.re.is_finite() {
            return Err(PhysicsError::NonFinite("atmosphere"));
        }
        Ok(ln_p.exp())
    }
}

impl Atmosphere for GreyIntegrated {
    fn residuals(&self, mass: f64, s: &PointAd, ctx: &SurfaceContext) -> PhysResult<[Ad; 2]> {
        let g = (s.r * s.r).recip() * (G * mass);
        let p_phot = self.photospheric_pressure(s.t, g, ctx)?;
        Ok([s.lnp - p_phot.ln(), luminosity_residual(s)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::constants::{LSUN, MSUN, RSUN};
    use crate::star::Physics;

    fn point(m: f64, r: f64, p: f64, t: f64, kappa: f64) -> PointAd {
        let c = |x: f64| Ad::from(x);
        PointAd {
            m,
            lnr: c(r.ln()),
            lnp: c(p.ln()),
            lnt: c(t.ln()),
            r: c(r),
            p: c(p),
            t: c(t),
            lum: c(LSUN),
            rho: c(1e-7),
            kappa: c(kappa),
            nabla: c(0.1),
            eps: c(0.0),
        }
    }

    #[test]
    fn simple_photosphere_residuals_vanish() {
        let (m, r, kappa) = (MSUN, RSUN, 0.3);
        let t = (LSUN / (FOUR_PI * r * r * SIGMA_SB)).powf(0.25);
        let p = 2.0 / 3.0 * G * m / (r * r) / kappa;
        let phys = Physics::from_config(&Config::default()).unwrap();
        let comp = Composition::scaled_solar(0.74, 0.017, 0.0);
        let ctx = SurfaceContext { eos: phys.eos.as_ref(), opacity: phys.opacity.as_ref(), comp: &comp };
        let res = EddingtonGrey.residuals(m, &point(m, r, p, t, kappa), &ctx).unwrap();
        assert!(res.iter().all(|x| x.re.abs() < 1e-12), "{res:?}");
    }

    #[test]
    fn integrated_giant_photosphere_near_rgb_tip() {
        // g ≈ 1 cm s⁻², T_eff = 3200 K: the gas pressure stays positive everywhere and the
        // photospheric pressure exceeds the radiation pressure.
        let phys = Physics::from_config(&Config::default()).unwrap();
        let comp = Composition::scaled_solar(0.70, 0.018, 3e-5);
        let ctx = SurfaceContext { eos: phys.eos.as_ref(), opacity: phys.opacity.as_ref(), comp: &comp };
        for g in [0.3, 1.0, 3.0] {
            let teff = 3200.0;
            let p = GreyIntegrated::default().photospheric_pressure(Ad::from(teff), Ad::from(g), &ctx).unwrap().re;
            let p_rad = A_RAD / 3.0 * teff.powi(4) * 0.75 * (4.0 / 3.0);
            assert!(p > 10.0 * p_rad && p.is_finite(), "g = {g}: P_phot = {p:e}, P_rad = {p_rad:e}");
        }
    }

    #[test]
    fn integrated_solar_photosphere() {
        // Solar photospheric pressure ≈ 1.0×10⁵ dyn cm⁻² (cf. ~0.6×10⁵ from the simple
        // estimate); the integral converges with the number of steps.
        let phys = Physics::from_config(&Config::default()).unwrap();
        let comp = Composition::scaled_solar(0.74, 0.0165, 3e-5);
        let ctx = SurfaceContext { eos: phys.eos.as_ref(), opacity: phys.opacity.as_ref(), comp: &comp };
        let g = Ad::from(G * MSUN / (RSUN * RSUN));
        let atm = GreyIntegrated::default();
        let p = atm.photospheric_pressure(Ad::from(5772.0), g, &ctx).unwrap().re;
        assert!((0.85e5..1.15e5).contains(&p), "P_phot = {p:e}");
        let fine = GreyIntegrated { steps: 512, ..atm }.photospheric_pressure(Ad::from(5772.0), g, &ctx).unwrap().re;
        assert!((p / fine - 1.0).abs() < 1e-5, "{p:e} vs {fine:e}");
    }
}

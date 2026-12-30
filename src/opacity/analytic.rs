//! Analytic opacity in the interpolation form of Kippenhahn, Weigert & Weiss (2012, §17.6):
//!
//!   κ = κ_m + [1/κ_H⁻ + 1/(κ_e + κ_bf + κ_ff)]⁻¹
//!
//! with electron scattering (including the Klein–Nishina/degeneracy correction),
//! Kramers bound-free (with the guillotine-factor fit t = 2.82 [ρ(1+X)]^0.2) and
//! free-free absorption, the H⁻ approximation, and a molecular floor κ_m = 0.1 Z.

use super::Opacity;
use crate::ad::{Ad, Real};
use crate::composition::Composition;

#[derive(Debug, Clone, Copy)]
pub struct AnalyticOpacity {
    /// Multiplier on the Kramers (bound-free + free-free) terms.
    pub kramers_scale: f64,
}

impl Default for AnalyticOpacity {
    fn default() -> Self {
        Self { kramers_scale: 1.0 }
    }
}

impl AnalyticOpacity {
    fn eval<S: Real>(&self, rho: S, t: S, comp: &Composition) -> S {
        let x = comp.hydrogen();
        let z = comp.metals().max(1.0e-6);
        let kappa_e = ((rho / (t * t) * 2.7e11 + 1.0) * ((t / 4.5e8).powf(0.86) + 1.0)).recip() * (0.2 * (1.0 + x));
        let t35 = t.powf(-3.5);
        let guillotine = (rho * (1.0 + x)).powf(0.2) * 2.82;
        let kappa_bf = rho * t35 / guillotine * (4.34e25 * z * (1.0 + x));
        let kappa_ff = rho * t35 * (3.68e22 * (1.0 - z) * (1.0 + x));
        let kappa_hm = (rho * z).sqrt() * t.powf(7.7) * 1.1e-25;
        let kappa_hot = kappa_e + (kappa_bf + kappa_ff) * self.kramers_scale;
        (kappa_hm.recip() + kappa_hot.recip()).recip() + 0.1 * z
    }
}

impl Opacity for AnalyticOpacity {
    fn kappa(&self, rho: f64, t: f64, comp: &Composition) -> f64 {
        self.eval(rho, t, comp)
    }

    fn kappa_ad(&self, rho: Ad, t: Ad, comp: &Composition) -> Ad {
        self.eval(rho, t, comp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn electron_scattering_limit() {
        let c = Composition::scaled_solar(0.7, 0.02, 0.0);
        let k = AnalyticOpacity::default().kappa(1e-6, 1e8, &c);
        let expected = 0.2 * 1.7 / (1.0 + (1e8f64 / 4.5e8).powf(0.86));
        assert!((k / expected - 1.0).abs() < 0.02, "kappa = {k}, expected {expected}");
    }

    #[test]
    fn kramers_scaling_in_the_interior() {
        // κ ∝ ρ T^{-3.5} where bound-free/free-free absorption dominates.
        let c = Composition::scaled_solar(0.7, 0.02, 0.0);
        let op = AnalyticOpacity::default();
        let (rho, t) = (1.0, 2.0e6);
        let nu_t = (op.kappa(rho, t * 1.01, &c) / op.kappa(rho, t / 1.01, &c)).ln() / (2.0 * 1.01f64.ln());
        assert!(nu_t < -2.5 && nu_t > -3.6, "d ln κ / d ln T = {nu_t}");
    }
}

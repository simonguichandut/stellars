//! Opacity: radiative (tables or analytic) combined with electron conduction.

mod analytic;
mod conductive;
mod tables;
mod type2;

pub use analytic::AnalyticOpacity;
pub use conductive::Conduction;
pub use tables::TableOpacity;

use crate::ad::Ad;
use crate::composition::Composition;

pub trait Opacity: Send + Sync {
    /// Rosseland mean opacity [cm² g^-1].
    fn kappa(&self, rho: f64, t: f64, comp: &Composition) -> f64;
    /// The same, differentiated.
    fn kappa_ad(&self, rho: Ad, t: Ad, comp: &Composition) -> Ad;
}

/// A radiative opacity combined with electron conduction: 1/κ = 1/κ_rad + 1/κ_cond.
pub struct WithConduction {
    pub radiative: Box<dyn Opacity>,
    pub conduction: Conduction,
}

impl Opacity for WithConduction {
    fn kappa(&self, rho: f64, t: f64, comp: &Composition) -> f64 {
        let (kr, kc) = (self.radiative.kappa(rho, t, comp), self.conduction.kappa(rho, t, comp.zbar()));
        kr * kc / (kr + kc)
    }

    fn kappa_ad(&self, rho: Ad, t: Ad, comp: &Composition) -> Ad {
        let (kr, kc) = (self.radiative.kappa_ad(rho, t, comp), self.conduction.kappa(rho, t, comp.zbar()));
        kr * kc / (kr + kc)
    }
}

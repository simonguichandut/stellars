//! Stellar winds.

mod blocker;
mod reimers;

pub use blocker::{Blocker, RgbAgbWind};
pub use reimers::Reimers;

/// What a wind prescription may depend on.
#[derive(Debug, Clone, Copy)]
pub struct WindInput {
    /// Total mass [g].
    pub mass: f64,
    /// Surface luminosity [erg s⁻¹].
    pub luminosity: f64,
    /// Photospheric radius [cm].
    pub radius: f64,
    /// Central ¹H and ⁴He mass fractions.
    pub x_center: f64,
    pub y_center: f64,
}

pub trait MassLoss: Send + Sync {
    /// Mass-loss rate [g s⁻¹], positive for mass leaving the star.
    fn mdot(&self, s: &WindInput) -> f64;
}

//! Equation of state.

mod fermi;
mod saha;

pub use fermi::{ElectronGas, electron_gas, fermi_dirac};

pub use saha::{MetalIonization, SahaEos};

use crate::ad::{Ad, Real};
use crate::composition::Composition;
use crate::error::PhysResult;

#[derive(Debug, Clone, Copy)]
pub struct EosState<S = f64> {
    pub rho: S,
    /// Mean molecular weight (per free particle, gas only).
    pub mu: S,
    /// Adiabatic temperature gradient (d ln T / d ln P)_s.
    pub nabla_ad: S,
    /// Specific heat at constant pressure [erg g^-1 K^-1].
    pub cp: S,
    /// δ = -(∂ ln ρ / ∂ ln T)_P.
    pub delta: S,
    /// α = (∂ ln ρ / ∂ ln P)_T.
    pub alpha: S,
    /// Specific enthalpy [erg g^-1].
    pub h: S,
    /// Ionized fraction of hydrogen.
    pub x_h_ion: S,
    /// Electron degeneracy parameter η = μ_e/kT (rest mass excluded).
    pub eta: S,
}

impl<S: Real> EosState<S> {
    pub fn re(&self) -> EosState<f64> {
        EosState {
            rho: self.rho.re(),
            mu: self.mu.re(),
            nabla_ad: self.nabla_ad.re(),
            cp: self.cp.re(),
            delta: self.delta.re(),
            alpha: self.alpha.re(),
            h: self.h.re(),
            x_h_ion: self.x_h_ion.re(),
            eta: self.eta.re(),
        }
    }
}

/// An equation of state in the natural variables of the structure solve, (P, T).
/// Implementations provide both a plain and a differentiated evaluation.
pub trait Eos: Send + Sync {
    fn state(&self, ln_p: f64, ln_t: f64, comp: &Composition) -> PhysResult<EosState>;
    fn state_ad(&self, ln_p: Ad, ln_t: Ad, comp: &Composition) -> PhysResult<EosState<Ad>>;
}

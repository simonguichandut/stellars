//! Nuclear reaction networks.

mod basic;
mod rates;
mod screening;

pub use basic::Basic;

/// Screening enhancement factor for charges z1, z2 (Chugunov et al. 2007).
pub fn screening_factor(z1: f64, z2: f64, rho: f64, t: f64, comp: &crate::composition::Composition) -> f64 {
    screening::chugunov(z1, z2, rho, t, comp.abar().recip(), comp.ye()).0
}

use crate::ad::{Ad, Real};
use crate::composition::{Composition, NSPEC};

#[derive(Debug, Clone, Copy)]
pub struct NetResult<S = f64> {
    /// dY_i/dt [mol g^-1 s^-1].
    pub dydt: [S; NSPEC],
    /// ∂(dY_i/dt)/∂Y_j.
    pub jac: [[S; NSPEC]; NSPEC],
    /// Energy deposited (neutrino losses already removed) [erg g^-1 s^-1].
    pub eps_nuc: S,
    /// Energy carried away by neutrinos [erg g^-1 s^-1].
    pub eps_nu: S,
    pub eps_pp: S,
    pub eps_cno: S,
    /// Helium burning (triple-α and α captures).
    pub eps_he: S,
}

impl<S: Real> NetResult<S> {
    pub fn zero() -> Self {
        let z = S::from(0.0);
        Self { dydt: [z; NSPEC], jac: [[z; NSPEC]; NSPEC], eps_nuc: z, eps_nu: z, eps_pp: z, eps_cno: z, eps_he: z }
    }
}

pub trait Network: Send + Sync {
    fn rates(&self, rho: f64, t: f64, comp: &Composition) -> NetResult;
    /// The same, differentiated with respect to the structure variables.
    fn rates_ad(&self, rho: Ad, t: Ad, comp: &Composition) -> NetResult<Ad>;
}

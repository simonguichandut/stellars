//! Convective energy transport.

mod mlt;

pub use mlt::Mlt;

use crate::ad::Ad;

#[derive(Debug, Clone, Copy)]
pub struct ConvInput<S = f64> {
    pub nabla_rad: S,
    pub nabla_ad: S,
    /// Pressure scale height [cm].
    pub hp: S,
    /// Local gravity [cm s^-2].
    pub g: S,
    pub rho: S,
    pub t: S,
    pub cp: S,
    pub kappa: S,
    pub delta: S,
    /// Time-dependent convection: the convective velocity at the start of the step and
    /// the step length. `None` for instantaneous (steady) mixing-length theory.
    pub tdc: Option<Tdc>,
}

/// Start-of-step state for time-dependent convection.
#[derive(Debug, Clone, Copy)]
pub struct Tdc {
    /// Convective velocity at the start of the step [cm s⁻¹].
    pub v_old: f64,
    /// Timestep [s].
    pub dt: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct ConvOutput<S = f64> {
    /// Actual temperature gradient d ln T / d ln P.
    pub nabla: S,
    /// Convective velocity [cm s^-1].
    pub v_conv: S,
    /// Diffusion coefficient for chemical mixing [cm² s^-1].
    pub d_mix: S,
    pub convective: bool,
}

pub trait Convection: Send + Sync {
    fn solve(&self, input: &ConvInput) -> ConvOutput;
    /// The same, differentiated with respect to the structure variables.
    fn solve_ad(&self, input: &ConvInput<Ad>) -> ConvOutput<Ad>;
}

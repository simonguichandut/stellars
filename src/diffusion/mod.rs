//! Microscopic element diffusion (gravitational settling, thermal and chemical diffusion).

mod burgers;

pub use burgers::Burgers;

use crate::composition::Composition;
use crate::star::PointState;

/// Ion species transported by diffusion: the network species plus "other metals".
pub const NION: usize = crate::composition::NSPEC + 1;

/// Diffusion velocities across one cell interface, linearised in the composition
/// gradients: w_s = w0_s + Σ_t g_st dX_t/dr  [cm/s], for ions s, t.
#[derive(Debug, Clone, Copy)]
pub struct InterfaceDiffusion {
    pub w0: [f64; NION],
    pub g: [[f64; NION]; NION],
}

pub trait ElementDiffusion: Send + Sync {
    /// Diffusion velocities between points `a` (inner) and `b` (outer).
    fn interface(
        &self,
        a: &PointState,
        b: &PointState,
        ca: &Composition,
        cb: &Composition,
    ) -> Option<InterfaceDiffusion>;
}

/// Mass fractions of the diffusing ions, including "other metals" as the last entry.
pub fn ion_fractions(c: &Composition) -> [f64; NION] {
    let mut x = [0.0; NION];
    x[..crate::composition::NSPEC].copy_from_slice(&c.x);
    x[NION - 1] = c.x_other;
    x
}

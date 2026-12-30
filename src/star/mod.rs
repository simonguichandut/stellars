//! The stellar model and the solvers that advance it.

pub mod composition_step;
pub mod initial;
mod mesh;
pub mod remesh;
mod model;
mod point;
pub mod structure;

pub use mesh::Mesh;
pub use model::Star;
pub use point::{OldPoint, PointAd, PointState};

use crate::atmosphere::{Atmosphere, EddingtonGrey, GreyIntegrated};
use crate::config::{AtmosphereKind, Config, MetalIonizationKind, OpacityKind};
use crate::convection::{Convection, Mlt};
use crate::diffusion::{Burgers, ElementDiffusion};
use crate::eos::{Eos, MetalIonization, SahaEos};
use crate::nuclear::{Network, Basic};
use crate::opacity::{AnalyticOpacity, Conduction, Opacity, TableOpacity, WithConduction};
use crate::wind::{Blocker, MassLoss, Reimers, RgbAgbWind};
use crate::constants::{MSUN, YEAR};

/// Exponential diffusive overshoot (Herwig 2000), as in MESA.
#[derive(Debug, Clone, Copy)]
pub struct Overshoot {
    /// e-folding parameter above convective zones (mixing outward).
    pub f_above: f64,
    /// e-folding parameter below convective zones (mixing inward).
    pub f_below: f64,
    pub f0: f64,
}

/// The set of microphysics and boundary-condition modules used by the solver.
pub struct Physics {
    pub eos: Box<dyn Eos>,
    pub opacity: Box<dyn Opacity>,
    pub network: Box<dyn Network>,
    pub convection: Box<dyn Convection>,
    pub wind: Box<dyn MassLoss>,
    /// Imposed mass loss: (target mass [g], rate [g/s]).
    pub relax_mass: Option<(f64, f64)>,
    pub atmosphere: Box<dyn Atmosphere>,
    pub diffusion: Option<Box<dyn ElementDiffusion>>,
    pub overshoot: Option<Overshoot>,
    pub thermal_neutrinos: bool,
    pub composition_in_eps_grav: bool,
    /// Scale of the nuclear energy release in the structure equations (MESA's
    /// `eps_nuc_factor`); abundances still change at the full rate.
    pub eps_nuc_factor: f64,
    /// Relax convective velocities over the turnover time instead of instantly.
    pub time_dependent_convection: bool,
}

impl Physics {
    pub fn from_config(cfg: &Config) -> anyhow::Result<Self> {
        let p = &cfg.physics;
        let opacity: Box<dyn Opacity> = match p.opacity {
            OpacityKind::Tables if p.opacity_type2 => {
                Box::new(TableOpacity::load_with_type2(&p.opacity_dir, p.zbase.unwrap_or(cfg.star.z))?)
            }
            OpacityKind::Tables => Box::new(TableOpacity::load(&p.opacity_dir)?),
            OpacityKind::Analytic => Box::new(AnalyticOpacity { kramers_scale: p.kramers_scale }),
        };
        let opacity: Box<dyn Opacity> = if p.conduction {
            let conduction = Conduction::load(&p.opacity_dir.join("condtabl.data"))?;
            Box::new(WithConduction { radiative: opacity, conduction })
        } else {
            opacity
        };
        Ok(Self {
            eos: Box::new(SahaEos {
                metals: match p.metal_ionization {
                    MetalIonizationKind::Saha => MetalIonization::Saha,
                    MetalIonizationKind::Full => MetalIonization::Full,
                },
                debye_huckel: p.eos_debye_huckel,
            }),
            opacity,
            network: Box::new(Basic),
            convection: Box::new(Mlt { alpha: p.alpha_mlt }),
            wind: Box::new(RgbAgbWind {
                rgb: Reimers { eta: p.reimers_eta },
                agb: Blocker { eta: p.blocker_eta },
                switch_y_center: p.rgb_to_agb_wind_switch,
            }),
            relax_mass: p.relax_mass_msun.map(|m| (m * MSUN, p.relax_mdot_msun_yr * MSUN / YEAR)),
            atmosphere: match p.atmosphere {
                AtmosphereKind::Simple => Box::new(EddingtonGrey) as Box<dyn Atmosphere>,
                AtmosphereKind::GreyIntegrated => Box::new(GreyIntegrated::default()),
            },
            diffusion: p.diffusion.then(|| Box::new(Burgers::default()) as Box<dyn ElementDiffusion>),
            thermal_neutrinos: p.thermal_neutrinos,
            composition_in_eps_grav: p.composition_in_eps_grav,
            eps_nuc_factor: p.eps_nuc_factor,
            time_dependent_convection: p.time_dependent_convection,
            overshoot: (p.overshoot_f_above > 0.0 || p.overshoot_f_below > 0.0).then_some(Overshoot {
                f_above: p.overshoot_f_above,
                f_below: p.overshoot_f_below,
                f0: p.overshoot_f0,
            }),
        })
    }
}

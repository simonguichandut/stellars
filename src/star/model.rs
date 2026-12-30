//! The stellar model state.

use std::path::Path;

use anyhow::Context;
use serde::{Deserialize, Serialize};

use super::{Mesh, PointState};
use crate::composition::{Composition, NSPEC};
use crate::constants::{FOUR_PI, SIGMA_SB};

/// On-disk form of a model: what is needed to continue an evolution. Local physics
/// (`Star::states`) is recomputed on loading.
#[derive(Serialize, Deserialize)]
struct SavedModel {
    format: u32,
    mass: f64,
    age: f64,
    model: usize,
    mesh_z: Vec<f64>,
    mesh_weight: f64,
    y: Vec<[f64; 4]>,
    x: Vec<[f64; NSPEC]>,
    x_other: Vec<f64>,
}

const FORMAT: u32 = 1;

#[derive(Debug, Clone)]
pub struct Star {
    pub mesh: Mesh,
    /// Total mass [g].
    pub mass: f64,
    /// Age [s].
    pub age: f64,
    pub model: usize,
    /// Structure variables per point: (ln r, ln P, ln T, L/L☉).
    pub y: Vec<[f64; 4]>,
    pub comp: Vec<Composition>,
    /// Local physics from the last converged structure solve.
    pub states: Vec<PointState>,
}

impl Star {
    /// Write the model as JSON (f64 values round-trip exactly).
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        let saved = SavedModel {
            format: FORMAT,
            mass: self.mass,
            age: self.age,
            model: self.model,
            mesh_z: self.mesh.z.clone(),
            mesh_weight: self.mesh.weight,
            y: self.y.clone(),
            x: self.comp.iter().map(|c| c.x).collect(),
            x_other: self.comp.iter().map(|c| c.x_other).collect(),
        };
        let file = std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
        serde_json::to_writer(std::io::BufWriter::new(file), &saved)?;
        Ok(())
    }

    /// Read a model written by `save`. `states` is left empty: it must be recomputed.
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let s: SavedModel = serde_json::from_reader(std::io::BufReader::new(file))
            .with_context(|| format!("reading {}", path.display()))?;
        anyhow::ensure!(s.format == FORMAT, "{}: model format {} (expected {FORMAT})", path.display(), s.format);
        // The mesh stores z for every point but the photosphere.
        let n = s.mesh_z.len() + 1;
        anyhow::ensure!(s.y.len() == n && s.x.len() == n && s.x_other.len() == n, "{}: inconsistent lengths", path.display());
        Ok(Self {
            mesh: Mesh::from_logit(s.mesh_z, s.mesh_weight),
            mass: s.mass,
            age: s.age,
            model: s.model,
            y: s.y,
            comp: s.x.into_iter().zip(s.x_other).map(|(x, x_other)| Composition { x, x_other }).collect(),
            states: Vec::new(),
        })
    }

    pub fn surface(&self) -> &PointState {
        self.states.last().expect("empty model")
    }

    pub fn center(&self) -> &PointState {
        &self.states[0]
    }

    pub fn radius(&self) -> f64 {
        self.surface().r
    }

    pub fn luminosity(&self) -> f64 {
        self.surface().lum
    }

    pub fn teff(&self) -> f64 {
        (self.luminosity() / (FOUR_PI * self.radius().powi(2) * SIGMA_SB)).powf(0.25)
    }

    /// ∫ f dm over the star.
    pub fn integrate(&self, f: impl Fn(&PointState) -> f64) -> f64 {
        self.states.iter().zip(&self.mesh.w).map(|(s, w)| f(s) * w * self.mass).sum()
    }

    /// Total energy E = ∫ (u − G m/r) dm [erg] (internal plus gravitational).
    pub fn total_energy(&self) -> f64 {
        self.integrate(|s| s.u - crate::constants::G * s.m / s.r)
    }

    /// Rate of change of E implied by sources and losses: ∫ (ε_nuc − ε_ν,th) dm − L
    /// [erg s^-1].
    pub fn energy_source(&self) -> f64 {
        self.integrate(|s| s.eps_nuc - s.eps_nu_th) - self.luminosity()
    }
}

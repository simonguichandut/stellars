//! Run configuration ("inlist"), read from TOML.

use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub star: StarConfig,
    pub physics: PhysicsConfig,
    pub numerics: NumericsConfig,
    pub output: OutputConfig,
    pub calibration: CalibrationConfig,
    pub stop: StopConfig,
}

/// Extra termination conditions (besides `numerics.max_age_yr` and `max_steps`),
/// checked after every step. Unset conditions are ignored.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StopConfig {
    /// Stop when log10(L/Lsun) exceeds this (MESA's `log_L_upper_limit`).
    pub log_l_upper: Option<f64>,
    /// Stop when log10(L/Lsun) falls below this (MESA's `log_L_lower_limit`).
    pub log_l_lower: Option<f64>,
    /// Stop when the hydrogen-rich envelope, M − M_He-core, falls below this [M☉]
    /// (MESA's `envelope_mass_limit`), once a helium core exists.
    pub envelope_mass_lower: Option<f64>,
    /// Stop when T_eff falls below this [K] (MESA's `Teff_lower_limit`).
    pub teff_lower: Option<f64>,
    /// Stop when the central hydrogen mass fraction falls below this
    /// (MESA's `xa_central_lower_limit` for h1).
    pub xc_lower: Option<f64>,
    /// Stop when the central helium mass fraction falls below this once central
    /// hydrogen is exhausted (core helium exhaustion).
    pub yc_lower: Option<f64>,
    /// Stop when log(L_He/L☉) exceeds this (helium ignition).
    pub log_l_he_upper: Option<f64>,
    /// Stop when the helium-core mass (X(¹H) < 0.1) exceeds this [M☉] (MESA's `he_core_mass_limit`).
    pub he_core_mass_upper: Option<f64>,
    /// Stop when the C/O core mass (X(⁴He) < 0.1) exceeds this [M☉].
    pub co_core_mass_upper: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StarConfig {
    pub mass_msun: f64,
    /// Initial helium mass fraction (X = 1 − Y − Z).
    pub y: f64,
    pub z: f64,
    pub x_he3: f64,
    /// Radius of the initial polytrope.
    pub r_guess_rsun: f64,
    /// Start from a saved model (written by a previous run with `save_model`) instead
    /// of building a ZAMS model. Mass and composition then come from the file.
    pub initial_model: Option<PathBuf>,
    /// Keep the age and model number of `initial_model` (by default both restart at 0,
    /// as with MESA's `set_initial_age`/`set_initial_model_number`).
    pub keep_age: bool,
    /// Start on the pre-main sequence (MESA's `create_pre_main_sequence_model`): a fully
    /// convective n = 1.5 polytrope with central temperature `pre_ms_t_center`, relaxed
    /// briefly by its own contraction. Otherwise the start is a ZAMS model.
    pub pre_ms: bool,
    /// Central temperature of the pre-main-sequence model [K] (MESA's `pre_ms_T_c`).
    pub pre_ms_t_center: f64,
}

impl Default for StarConfig {
    fn default() -> Self {
        Self {
            mass_msun: 1.0,
            y: 0.28,
            z: 0.02,
            x_he3: 3.0e-5,
            r_guess_rsun: 0.9,
            initial_model: None,
            keep_age: false,
            pre_ms: false,
            pre_ms_t_center: 9.0e5,
        }
    }
}

impl StarConfig {
    pub fn x(&self) -> f64 {
        1.0 - self.y - self.z
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AtmosphereKind {
    Simple,
    GreyIntegrated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MetalIonizationKind {
    Saha,
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpacityKind {
    /// OPAL + Ferguson tables (GS98 mixture).
    Tables,
    /// Kramers + H⁻ + electron scattering fit.
    Analytic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PhysicsConfig {
    pub alpha_mlt: f64,
    pub reimers_eta: f64,
    /// Blöcker (1995) AGB wind scaling (MESA's `Blocker_scaling_factor`); used once
    /// X_c < 0.01 and Y_c < `rgb_to_agb_wind_switch`. 0 turns it off.
    pub blocker_eta: f64,
    /// Central ⁴He below which the AGB wind replaces Reimers (MESA's
    /// `RGB_to_AGB_wind_switch`).
    pub rgb_to_agb_wind_switch: f64,
    /// Remove mass from the surface at `relax_mdot_msun_yr` (in addition to winds)
    /// until the total mass reaches this value (MESA's `relax_mass`).
    pub relax_mass_msun: Option<f64>,
    pub relax_mdot_msun_yr: f64,
    pub opacity: OpacityKind,
    /// Directory with MESA-format `gs98_z*` and `lowT_fa05_gs98_z*` tables.
    pub opacity_dir: PathBuf,
    /// Multiplier on the bound-free + free-free terms of the analytic opacity.
    pub kramers_scale: f64,
    /// Blend in the OPAL Type 2 (C/O-enhanced) tables where helium-burning products are
    /// present (with `opacity = "tables"`).
    pub opacity_type2: bool,
    /// Include in ε_grav the change of internal energy at fixed (P, T) caused by
    /// composition changes (burning and mixing), lagged by one step (MESA's
    /// `include_composition_in_eps_grav`).
    pub composition_in_eps_grav: bool,
    /// Base metallicity of the opacity tables (MESA's `Zbase`); defaults to `star.z`.
    pub zbase: Option<f64>,
    /// Add electron conduction (Cassisi et al. 2007 tables, `condtabl.data` in
    /// `opacity_dir`) to the radiative opacity.
    pub conduction: bool,
    /// Metal ionization in the EOS: "saha" (every stage) or "full".
    pub metal_ionization: MetalIonizationKind,
    /// Debye–Hückel Coulomb correction in the EOS (pressure, energy and lowering of
    /// ionization potentials); otherwise ion-sphere lowering only.
    pub eos_debye_huckel: bool,
    /// Outer boundary condition: "simple" (P = 2/3 g/κ at the photosphere) or
    /// "grey_integrated" (hydrostatic integration of an Eddington grey atmosphere).
    pub atmosphere: AtmosphereKind,
    /// Gravitational settling, thermal and chemical diffusion (Burgers equations).
    pub diffusion: bool,
    /// Thermal neutrino losses (Itoh et al. 1996).
    pub thermal_neutrinos: bool,
    /// Exponential overshoot e-folding length (in pressure scale heights) above
    /// convective zones, e.g. convective cores (0 = off).
    pub overshoot_f_above: f64,
    /// Same, below convective zones, e.g. the convective envelope (0 = off).
    pub overshoot_f_below: f64,
    /// Overshoot starts this many pressure scale heights inside the convective boundary.
    pub overshoot_f0: f64,
    /// Scale of the nuclear energy release (MESA's `eps_nuc_factor`); 0 switches the
    /// heating off, e.g. for white-dwarf cooling.
    pub eps_nuc_factor: f64,
    /// Time-dependent convection: convective velocities relax towards their MLT values
    /// over the turnover time (MESA's default `MLT_option = 'TDC'`). Needed when the
    /// timestep is much shorter than the envelope turnover time, e.g. through the
    /// helium flash of a red giant.
    pub time_dependent_convection: bool,
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self {
            alpha_mlt: 1.9,
            reimers_eta: 0.5,
            blocker_eta: 0.0,
            rgb_to_agb_wind_switch: 1.0e-4,
            relax_mass_msun: None,
            relax_mdot_msun_yr: 1.0e-7,
            opacity: OpacityKind::Tables,
            opacity_dir: PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/data/kap")),
            kramers_scale: 1.0,
            opacity_type2: true,
            composition_in_eps_grav: true,
            zbase: None,
            conduction: true,
            metal_ionization: MetalIonizationKind::Saha,
            eos_debye_huckel: true,
            atmosphere: AtmosphereKind::GreyIntegrated,
            diffusion: true,
            thermal_neutrinos: true,
            overshoot_f_above: 0.0,
            overshoot_f_below: 0.0,
            overshoot_f0: 0.0,
            eps_nuc_factor: 1.0,
            time_dependent_convection: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NumericsConfig {
    pub n_zones: usize,
    /// Fractional mass of the innermost point.
    pub q_center: f64,
    /// 1 - q of the point just below the photosphere.
    pub surface_dq: f64,
    /// Weight of the linear-in-q term of the mesh coordinate (more = more points in the bulk).
    pub mesh_bulk_weight: f64,
    pub dt_init_yr: f64,
    pub dt_max_yr: f64,
    /// Envelope thermal damping: where T < `envelope_t_max`, ε_grav uses the effective
    /// step max(dt, `envelope_min_dt_yr`) (smoothly blended over a factor 2 in T). This
    /// lowers the heat capacity of the outer envelope by dt/dt_eff when dt is short, so
    /// that backward Euler damps the fast (hours) unstable thermal mode of very cool
    /// giant envelopes, while the core (e.g. a helium flash) keeps the true step. Off by
    /// default; see `validation/full_evolution.md`.
    pub envelope_min_dt_yr: Option<f64>,
    pub envelope_t_max: f64,
    /// Share θ of each interval's mass given to its outer point in the energy equation
    /// and in integrals (½: trapezoid). See `Mesh::theta`.
    pub energy_eq_theta: f64,
    pub dt_growth: f64,
    /// The run aborts if failed steps push dt below this (helium flashes need steps of
    /// hours).
    pub min_dt_yr: f64,
    /// Max change per step of X(¹H) or X(⁴He) at the centre, by all processes.
    pub max_dx: f64,
    /// Max drop per step of X(¹H), X(⁴He) or X(¹²C) by nuclear burning in any point
    /// (for abundances above 10⁻⁴; MESA's `dX_nuc_drop_limit`).
    pub max_dx_burn: f64,
    /// Max changes per step of log T_c, log ρ_c, log L, log T_eff, and of log L_He
    /// once L_He > 10⁻² L☉ (MESA's `delta_lg*_limit`).
    pub max_dlogt_center: f64,
    pub max_dlogrho_center: f64,
    pub max_dlogl: f64,
    pub max_dlogteff: f64,
    pub max_dlogl_he: f64,
    pub max_age_yr: f64,
    pub max_steps: usize,
    pub newton_max_iter: usize,
    pub newton_tol: f64,
    /// From this Newton iteration on, points found radiative stay radiative for the
    /// rest of the step's iterations (MESA's `make_gradr_sticky_in_solver_iters` is 3).
    pub sticky_radiative_after: Option<usize>,
    /// Check conservation and consistency invariants after every step (slower).
    pub check_invariants: bool,
    pub remesh: RemeshConfig,
}

impl Default for NumericsConfig {
    fn default() -> Self {
        Self {
            n_zones: 800,
            q_center: 1.0e-6,
            surface_dq: 1.0e-11,
            mesh_bulk_weight: 25.0,
            dt_init_yr: 1.0e4,
            envelope_min_dt_yr: None,
            envelope_t_max: 1.0e5,
            energy_eq_theta: 0.5,
            dt_max_yr: 1.0e7,
            dt_growth: 1.25,
            min_dt_yr: 1.0e-6,
            max_dx: 0.005,
            max_dx_burn: 0.05,
            max_dlogt_center: 0.01,
            max_dlogrho_center: 0.05,
            max_dlogl: 0.1,
            max_dlogteff: 0.01,
            max_dlogl_he: 0.025,
            max_age_yr: 4.57e9,
            max_steps: 5000,
            newton_max_iter: 40,
            sticky_radiative_after: None,
            newton_tol: 1.0e-8,
            check_invariants: false,
            remesh: RemeshConfig::default(),
        }
    }
}

/// Adaptive remeshing: each interval should change no quantity by more than its
/// tolerance (MESA-style mesh function).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RemeshConfig {
    pub enabled: bool,
    /// Remesh when some interval exceeds its tolerance by this factor...
    pub trigger: f64,
    /// ...or every this many steps (0 = only on trigger).
    pub interval: usize,
    /// Do not remesh after steps shorter than this. Interpolating the steep profiles of
    /// a helium flash at its peak (L changing by orders of magnitude between points)
    /// leaves Newton a starting guess it cannot recover from.
    pub min_dt_yr: Option<f64>,
    pub max_dlnp: f64,
    pub max_dlnt: f64,
    pub max_dlnr: f64,
    pub max_dx: f64,
    /// Smallest interval (fraction of the mass) the composition criterion may ask for.
    pub min_dq_composition: f64,
    /// Baseline spacing in the mesh coordinate ξ = W q + ln(q/(1−q)).
    pub max_dxi: f64,
    /// Maximum ratio of neighbouring interval sizes.
    pub max_ratio: f64,
}

impl Default for RemeshConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            trigger: 1.6,
            min_dt_yr: None,
            interval: 0,
            max_dlnp: 0.1,
            max_dlnt: 0.04,
            max_dlnr: 0.05,
            max_dx: 0.01,
            min_dq_composition: 1.0e-5,
            max_dxi: 0.1,
            max_ratio: 1.3,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OutputConfig {
    pub dir: PathBuf,
    pub profile_interval: usize,
    /// Write the final model to `final.model.json` (loadable with `initial_model`).
    pub save_model: bool,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self { dir: PathBuf::from("output"), profile_interval: 50, save_model: false }
    }
}

/// Solar calibration: adjust α_MLT, Y and Z so that L, R and the surface Z/X
/// match the targets at `numerics.max_age_yr`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CalibrationConfig {
    pub target_l_lsun: f64,
    pub target_r_rsun: f64,
    /// Present-day photospheric Z/X (GS98: 0.0229). Set ≤ 0 to keep Z fixed.
    pub target_zx: f64,
    /// Convergence tolerance on |ln(value/target)|.
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self { target_l_lsun: 1.0, target_r_rsun: 1.0, target_zx: 0.0229, tol: 1.0e-3, max_iter: 10 }
    }
}

impl Config {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing config {}", path.display()))
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        std::fs::write(path, toml::to_string_pretty(self)?)
            .with_context(|| format!("writing {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toml_round_trip_and_unknown_keys() {
        let dir = std::env::temp_dir().join(format!("stellars-config-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.toml");
        let mut cfg = Config::default();
        cfg.physics.alpha_mlt = 1.234;
        cfg.numerics.remesh.max_ratio = 1.5;
        cfg.save(&path).unwrap();
        let back = Config::load(&path).unwrap();
        assert_eq!(back.physics.alpha_mlt, 1.234);
        assert_eq!(back.numerics.remesh.max_ratio, 1.5);
        assert!((back.star.x() + back.star.y + back.star.z - 1.0).abs() < 1e-15);
        std::fs::write(&path, "[physics]\nalpha = 2.0\n").unwrap();
        assert!(Config::load(&path).is_err(), "unknown keys must be rejected");
        std::fs::remove_dir_all(&dir).ok();
    }
}

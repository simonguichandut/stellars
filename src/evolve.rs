//! Time evolution: timestep control, retries, remeshing and output.

use anyhow::Context;

use crate::composition::Species;
use crate::config::Config;
use crate::constants::*;
use crate::output::{HistoryRow, Output};
use crate::star::composition_step::{burn_all, transport};
use crate::star::structure::{self, NewtonOptions, StepContext};
use crate::invariants;
use crate::star::{Physics, Star, initial, remesh};
use crate::wind::WindInput;

struct StepInfo {
    iters: usize,
    /// Largest drop of X(¹H), X(⁴He), X(¹²C) by burning in any point.
    dx_burn: f64,
    /// Largest change of X(¹H), X(⁴He) at the centre.
    dx_center: f64,
    mdot: f64,
}

/// Summary of a finished run.
#[derive(Debug, Clone)]
pub struct RunSummary {
    pub age_yr: f64,
    pub l_lsun: f64,
    pub r_rsun: f64,
    pub teff: f64,
    pub zx_surf: f64,
    pub y_surf: f64,
    pub r_cz_base: f64,
    pub x_center: f64,
    pub m_conv_core_msun: f64,
    pub l_pp_lsun: f64,
    pub l_cno_lsun: f64,
    pub models: usize,
    /// Why the run ended.
    pub stop_reason: String,
}

#[derive(Debug, Clone, Copy)]
pub struct RunOptions {
    /// Write history and profiles.
    pub write_output: bool,
    /// Log every step at info level (otherwise debug).
    pub verbose: bool,
}

/// Advance the star by `dt`. On error the star is left unchanged.
fn try_step(
    star: &mut Star,
    phys: &Physics,
    opts: &NewtonOptions,
    dt: f64,
    check: bool,
    nm_envelope_dt: Option<(f64, f64)>,
) -> anyhow::Result<StepInfo> {
    let mut mdot = phys.wind.mdot(&WindInput {
        mass: star.mass,
        luminosity: star.luminosity(),
        radius: star.radius(),
        x_center: star.comp[0].get(Species::H1),
        y_center: star.comp[0].get(Species::He4),
    });
    let mut floor = 0.0;
    if let Some((target, rate)) = phys.relax_mass
        && star.mass > target
    {
        mdot += rate;
        floor = target;
    }
    let new_mass = (star.mass - mdot * dt).max(floor);
    let mdot = (star.mass - new_mass) / dt;
    // Mass leaves through the surface. Interior points keep their mass coordinate; in
    // the outer layer the old structure is matched by exterior mass fraction (the
    // envelope keeps its thermal structure), while the composition is remapped by
    // mass coordinate, so that only the material at the top is lost.
    let mesh = star.mesh.after_mass_loss(star.mass, new_mass);
    let remapped;
    let comp_old: &[crate::composition::Composition] = if new_mass < star.mass {
        remapped = remesh::remap_composition_in_mass(&star.mesh, star.mass, &star.comp, &mesh, new_mass);
        &remapped
    } else {
        &star.comp
    };
    // Composition term of ε_grav: u at the old (P, T) with the current composition,
    // against u when the old structure was computed (before the last burn and mixing).
    let du_comp: Option<Vec<f64>> = (phys.composition_in_eps_grav && star.states.len() == comp_old.len())
        .then(|| {
            star.states
                .iter()
                .zip(comp_old)
                .map(|(s, c)| phys.eos.state(s.lnp, s.lnt, c).map(|e| e.h - s.p / e.rho - s.u))
                .collect::<Result<Vec<f64>, _>>()
        })
        .transpose()?;
    let v_old: Option<Vec<f64>> = (phys.time_dependent_convection && star.states.len() == star.y.len())
        .then(|| star.states.iter().map(|s| s.v_conv).collect());
    let ctx = StepContext {
        mesh: &mesh,
        mass: new_mass,
        comp: comp_old,
        old: Some(&star.y),
        dt,
        du_comp: du_comp.as_deref(),
        old_v_conv: v_old.as_deref(),
        envelope_dt: nm_envelope_dt,
    };
    let mut y = star.y.clone();
    let (states, iters) = structure::solve(phys, &ctx, &mut y, opts)?;

    let mut comp = burn_all(phys.network.as_ref(), comp_old, &states, dt)?;
    // Timestep control (as MESA's defaults): drops of X(H1), X(He4), X(C12) by nuclear
    // burning in any point, and changes of X(H1), X(He4) by all processes at the
    // centre. Mixing elsewhere is not limited: where a convective boundary moves into
    // a composition gradient, the newly mixed cells change by O(ΔX) whatever the step.
    let dx_burn = comp
        .iter()
        .zip(comp_old)
        .flat_map(|(new, old)| {
            [Species::H1, Species::He4, Species::C12].map(|s| if old.get(s) > 1e-4 { old.get(s) - new.get(s) } else { 0.0 })
        })
        .fold(0.0, f64::max);
    let before = check.then(|| invariants::species_masses(&mesh, new_mass, &comp));
    transport(phys, &mesh, new_mass, &mut comp, &states, dt)?;
    if let Some(before) = before {
        let after = invariants::species_masses(&mesh, new_mass, &comp);
        invariants::species_conserved(&before, &after, new_mass, 1e-12, "transport")?;
        invariants::composition_normalized(&comp, 1e-12)?;
        invariants::structure_monotonic(&states)?;
        invariants::energy_budget(&mesh, new_mass, &states, 1e-6)?;
    }

    let dx_center = [Species::H1, Species::He4]
        .map(|s| (comp[0].get(s) - comp_old[0].get(s)).abs())
        .into_iter()
        .fold(0.0, f64::max);

    star.y = y;
    star.states = states;
    star.comp = comp;
    star.mesh = mesh;
    star.mass = new_mass;
    star.age += dt;
    star.model += 1;
    Ok(StepInfo { iters, dx_burn, dx_center, mdot })
}

/// Remesh if the mesh function asks for it, then re-evaluate the local physics.
fn maybe_remesh(star: &mut Star, phys: &Physics, cfg: &Config, force: bool, dt: f64) -> anyhow::Result<()> {
    let rc = &cfg.numerics.remesh;
    if !rc.enabled || (!force && rc.min_dt_yr.is_some_and(|m| dt < m * YEAR)) {
        return Ok(());
    }
    let worst = remesh::worst_interval(star, rc);
    let periodic = rc.interval > 0 && star.model % rc.interval == 0;
    if !(force || periodic || worst > rc.trigger) {
        return Ok(());
    }
    let n_old = star.y.len();
    let before = invariants::species_masses(&star.mesh, star.mass, &star.comp);
    remesh::remesh(star, rc);
    if cfg.numerics.check_invariants {
        let after = invariants::species_masses(&star.mesh, star.mass, &star.comp);
        invariants::species_conserved(&before, &after, star.mass, 1e-13, "remesh")?;
        invariants::mesh_consistent(&star.mesh)?;
        invariants::composition_normalized(&star.comp, 1e-12)?;
    }
    let ctx = StepContext { mesh: &star.mesh, mass: star.mass, comp: &star.comp, old: None, dt: 0.0, du_comp: None, old_v_conv: None, envelope_dt: None };
    star.states = ctx.eval_all(phys, &star.y).context("evaluating remeshed model")?;
    log::debug!("remeshed at model {}: {} -> {} points (worst interval {:.2})", star.model, n_old, star.y.len(), worst);
    Ok(())
}

pub fn run(cfg: &Config, ro: RunOptions) -> anyhow::Result<RunSummary> {
    let phys = Physics::from_config(cfg)?;
    let nm = &cfg.numerics;
    let mut out = if ro.write_output { Some(Output::create(&cfg.output.dir)?) } else { None };
    let step_level = if ro.verbose { log::Level::Info } else { log::Level::Debug };

    let mut star = if let Some(path) = &cfg.star.initial_model {
        let mut star = Star::load(path)?;
        if !cfg.star.keep_age {
            star.age = 0.0;
            star.model = 0;
        }
        let ctx = StepContext { mesh: &star.mesh, mass: star.mass, comp: &star.comp, old: None, dt: 0.0, du_comp: None, old_v_conv: None, envelope_dt: None };
        star.states = ctx.eval_all(&phys, &star.y).context("evaluating loaded model")?;
        log::info!("loaded model {} from {} (age {:.4e} yr)", star.model, path.display(), star.age / YEAR);
        star
    } else {
        log::log!(step_level, "building initial polytrope ({} points)", nm.n_zones);
        let mut star = initial::polytrope(cfg, &phys);
        if cfg.star.pre_ms {
            initial::relax_pre_ms(&mut star, &phys, cfg, step_level).context("relaxing the pre-main-sequence model")?;
            maybe_remesh(&mut star, &phys, cfg, true, 0.0)?;
            initial::relax_pre_ms(&mut star, &phys, cfg, step_level).context("relaxing the remeshed pre-main-sequence model")?;
        } else {
            initial::relax_to_zams(&mut star, &phys, cfg, step_level).context("relaxing to ZAMS")?;
            maybe_remesh(&mut star, &phys, cfg, true, 0.0)?;
            initial::relax_to_zams(&mut star, &phys, cfg, step_level).context("relaxing remeshed ZAMS")?;
        }
        star.age = 0.0;
        star
    };
    if star.mesh.theta != nm.energy_eq_theta {
        star.mesh = star.mesh.clone().with_theta(nm.energy_eq_theta);
        let ctx = StepContext {
            mesh: &star.mesh,
            mass: star.mass,
            comp: &star.comp,
            old: None,
            dt: 0.0,
            du_comp: None,
            old_v_conv: None,
            envelope_dt: None,
        };
        star.states = ctx.eval_all(&phys, &star.y)?;
    }
    log::log!(
        step_level,
        "start: L = {:.4} Lsun, R = {:.4} Rsun, Teff = {:.0} K, Tc = {:.4e} K, {} points",
        star.luminosity() / LSUN,
        star.radius() / RSUN,
        star.teff(),
        star.center().t,
        star.y.len()
    );
    if let Some(o) = &mut out {
        o.write_profile(&star)?;
        o.write_history(&HistoryRow::from_star(&star, 0.0, 0.0, 0))?;
    }

    let opts = NewtonOptions {
        max_iter: nm.newton_max_iter,
        tol: nm.newton_tol,
        max_dln: 0.2,
        sticky_radiative_after: nm.sticky_radiative_after,
    };
    let max_age = nm.max_age_yr * YEAR;
    let mut dt = nm.dt_init_yr * YEAR;
    let mut stop_reason = String::from("max_age_yr");
    let mut prev_row = HistoryRow::from_star(&star, 0.0, 0.0, 0);
    let mut limiter: &'static str = "initial";
    let mut e_err_run = 0.0;
    loop {
        if star.age >= max_age * (1.0 - 1e-12) {
            break;
        }
        if star.model >= nm.max_steps {
            stop_reason = "max_steps".into();
            break;
        }
        dt = dt.min(nm.dt_max_yr * YEAR).min(max_age - star.age);
        let (e_start, m_start, surf_start) = (star.total_energy(), star.mass, star.surface().u - G * star.mass / star.radius());
        let envelope_dt = nm.envelope_min_dt_yr.map(|d| (d * YEAR, nm.envelope_t_max));
        let info = match try_step(&mut star, &phys, &opts, dt, nm.check_invariants, envelope_dt) {
            Ok(info) => info,
            Err(e) if e.is::<invariants::Violation>() => return Err(e.context(format!("model {}", star.model))),
            Err(e) => {
                log::warn!("step failed at dt = {:.3e} yr: {e}; retrying with dt/2", dt / YEAR);
                dt *= 0.5;
                if dt <= nm.min_dt_yr * YEAR {
                    // Keep the last converged model for restarting or debugging.
                    if out.is_some() {
                        let path = cfg.output.dir.join("last_good.model.json");
                        star.save(&path)?;
                        log::error!("saved the last converged model to {}", path.display());
                    }
                    anyhow::bail!("timestep collapsed at model {}: {e}", star.model);
                }
                continue;
            }
        };
        let mut row = HistoryRow::from_star(&star, dt, info.mdot, info.iters);
        row.dt_limiter = limiter;
        // Energy conservation, consistent with the backward-Euler step: sources at the
        // end of the step; mass lost carries the specific energy of the surface.
        let e_end = star.total_energy();
        let e_lost = surf_start * (star.mass - m_start);
        let err = (e_end - e_start - e_lost - dt * star.energy_source()) / e_end.abs();
        e_err_run += err;
        row.rel_e_err = err;
        row.rel_run_e_err = e_err_run;
        let prev = std::mem::replace(&mut prev_row, row.clone());
        log::log!(
            step_level,
            "model {:5}  age={:.4e} yr  dt={:.2e}  L={:.4}  R={:.4}  Teff={:.0}  Xc={:.4}  Ys={:.4}  n={}  iters={}",
            star.model,
            row.age_yr,
            row.dt_yr,
            row.luminosity_lsun,
            row.radius_rsun,
            row.teff,
            row.x_center,
            row.y_surf,
            star.y.len(),
            info.iters
        );
        if let Some(o) = &mut out {
            o.write_history(&row)?;
            if cfg.output.profile_interval > 0 && star.model % cfg.output.profile_interval == 0 {
                o.write_profile(&star)?;
            }
        }
        if let Some(reason) = stop_condition(&cfg.stop, &row) {
            log::info!("stopping: {reason}");
            stop_reason = reason;
            break;
        }
        maybe_remesh(&mut star, &phys, cfg, false, dt)?;

        // Next timestep: the smallest ratio of limit to change.
        let mut factor = nm.dt_growth;
        limiter = "growth";
        let dlog = |a: f64, b: f64| (a.log10() - b.log10()).abs();
        let mut changes = vec![
            ("dx_burn", info.dx_burn, nm.max_dx_burn),
            ("dx_center", info.dx_center, nm.max_dx),
            ("dlogt_center", dlog(row.t_center, prev.t_center), nm.max_dlogt_center),
            ("dlogrho_center", dlog(row.rho_center, prev.rho_center), nm.max_dlogrho_center),
            ("dlogl", dlog(row.luminosity_lsun, prev.luminosity_lsun), nm.max_dlogl),
            ("dlogteff", dlog(row.teff, prev.teff), nm.max_dlogteff),
        ];
        if row.l_he_lsun > 1e-2 && prev.l_he_lsun > 1e-2 {
            changes.push(("dlogl_he", dlog(row.l_he_lsun, prev.l_he_lsun), nm.max_dlogl_he));
        }
        for (name, change, limit) in changes {
            if change > 0.0 && limit / change < factor {
                factor = limit / change;
                limiter = name;
            }
        }
        if info.iters > 12 && factor > 0.8 {
            factor = 0.8;
            limiter = "newton";
        }
        dt *= factor.max(0.2);
    }
    let last = HistoryRow::from_star(&star, dt, 0.0, 0);
    if let Some(o) = &out {
        let path = o.write_profile(&star)?;
        log::info!("final profile: {}", path.display());
        if cfg.output.save_model {
            let path = cfg.output.dir.join("final.model.json");
            star.save(&path)?;
            log::info!("saved model: {}", path.display());
        }
    }
    Ok(RunSummary {
        age_yr: star.age / YEAR,
        l_lsun: last.luminosity_lsun,
        r_rsun: last.radius_rsun,
        teff: last.teff,
        zx_surf: last.z_surf / last.x_surf,
        y_surf: last.y_surf,
        r_cz_base: last.r_cz_base_rsun / last.radius_rsun,
        x_center: last.x_center,
        m_conv_core_msun: last.m_conv_core_msun,
        l_pp_lsun: last.l_pp_lsun,
        l_cno_lsun: last.l_cno_lsun,
        models: star.model,
        stop_reason,
    })
}

/// The first user-set termination condition met by the latest model, if any.
fn stop_condition(stop: &crate::config::StopConfig, row: &HistoryRow) -> Option<String> {
    if let Some(lim) = stop.log_l_upper
        && row.luminosity_lsun.log10() > lim
    {
        return Some(format!("log L = {:.4} > log_l_upper = {lim}", row.luminosity_lsun.log10()));
    }
    if let Some(lim) = stop.log_l_lower
        && row.luminosity_lsun.log10() < lim
    {
        return Some(format!("log L = {:.4} < log_l_lower = {lim}", row.luminosity_lsun.log10()));
    }
    if let Some(lim) = stop.envelope_mass_lower
        && row.m_he_core_msun > 0.0
        && row.mass_msun - row.m_he_core_msun < lim
    {
        return Some(format!(
            "envelope mass = {:.3e} < envelope_mass_lower = {lim}",
            row.mass_msun - row.m_he_core_msun
        ));
    }
    if let Some(lim) = stop.teff_lower
        && row.teff < lim
    {
        return Some(format!("Teff = {:.0} K < teff_lower = {lim}", row.teff));
    }
    if let Some(lim) = stop.xc_lower
        && row.x_center < lim
    {
        return Some(format!("Xc = {:.3e} < xc_lower = {lim}", row.x_center));
    }
    if let Some(lim) = stop.yc_lower
        && row.y_center < lim
        && row.x_center < 1e-6
    {
        return Some(format!("Yc = {:.3e} < yc_lower = {lim}", row.y_center));
    }
    if let Some(lim) = stop.co_core_mass_upper
        && row.m_co_core_msun > lim
    {
        return Some(format!("M_CO = {:.4} > co_core_mass_upper = {lim}", row.m_co_core_msun));
    }
    if let Some(lim) = stop.he_core_mass_upper
        && row.m_he_core_msun > lim
    {
        return Some(format!("M_He = {:.4} > he_core_mass_upper = {lim}", row.m_he_core_msun));
    }
    if let Some(lim) = stop.log_l_he_upper
        && row.l_he_lsun.log10() > lim
    {
        return Some(format!("log L_He = {:.3} > log_l_he_upper = {lim}", row.l_he_lsun.log10()));
    }
    None
}

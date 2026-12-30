//! stellars: a prototype 1D stellar evolution code.

use stellars::{calibrate, config, evolve};

use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(version, about = "Prototype 1D stellar evolution code")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Evolve a star as described by a TOML config file.
    Run {
        config: PathBuf,
        /// Check conservation and consistency invariants after every step.
        #[arg(long)]
        check: bool,
    },
    /// Solar calibration: tune alpha_MLT, Y and Z to match L, R and Z/X at the target age.
    Calibrate { config: PathBuf },
}

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    match Cli::parse().command {
        Command::Run { config, check } => {
            let mut cfg = config::Config::load(&config)?;
            cfg.numerics.check_invariants |= check;
            let s = evolve::run(&cfg, evolve::RunOptions { write_output: true, verbose: true })?;
            log::info!(
                "done ({}): age = {:.4e} yr, L = {:.4} Lsun, R = {:.4} Rsun, Teff = {:.0} K, Ys = {:.4}, (Z/X)s = {:.4}, r_cz = {:.3} R",
                s.stop_reason, s.age_yr, s.l_lsun, s.r_rsun, s.teff, s.y_surf, s.zx_surf, s.r_cz_base
            );
            Ok(())
        }
        Command::Calibrate { config } => calibrate::run(&config::Config::load(&config)?),
    }
}

//! Shared helpers for the integration tests.

#![allow(dead_code)]

use stellars::config::Config;
use stellars::star::{Physics, Star, initial};

/// A solar configuration with a coarser initial mesh, for speed.
pub fn solar_config() -> Config {
    let mut cfg = Config::load(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/inlists/sun.toml"))).unwrap();
    cfg.numerics.n_zones = 400;
    cfg
}

/// A relaxed ZAMS model.
pub fn zams(cfg: &Config) -> (Physics, Star) {
    let phys = Physics::from_config(cfg).unwrap();
    let mut star = initial::polytrope(cfg, &phys);
    initial::relax_to_zams(&mut star, &phys, cfg, log::Level::Debug).unwrap();
    (phys, star)
}

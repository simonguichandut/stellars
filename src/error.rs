use thiserror::Error;

#[derive(Debug, Error)]
pub enum PhysicsError {
    #[error("EOS failure: {0}")]
    Eos(String),
    #[error("non-finite value in {0}")]
    NonFinite(&'static str),
    #[error("did not converge: {0}")]
    NoConvergence(String),
    #[error("singular matrix at row {0}")]
    Singular(usize),
}

pub type PhysResult<T> = Result<T, PhysicsError>;

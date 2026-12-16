use thiserror::Error;

#[derive(Debug, Error)]
pub enum SynCodeError {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("workspace path violation: {0}")]
    PathViolation(String),

    #[error("scope violation: {0}")]
    ScopeViolation(String),

    #[error("tool error ({tool}): {message}")]
    Tool { tool: String, message: String },

    #[error("provider error (HTTP {status}): {message}")]
    ProviderHttp { status: u16, message: String },

    #[error("provider error: {0}")]
    Provider(String),

    #[error("git error: {0}")]
    Git(String),

    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("http transport error: {0}")]
    Http(#[from] reqwest::Error),
}

pub type Result<T> = std::result::Result<T, SynCodeError>;

use serde::Deserialize;

const REPO: &str = "mlm-games/recko";
const SELF_VERSION: &str = env!("CARGO_PKG_VERSION");
const RELEASES_PER_PAGE: u32 = 30;

#[derive(Debug, Clone)]
pub enum Outcome {
    UpToDate,
    Available(String),
    Unpublished,
    Failed(String),
}

enum CheckError {
    NotPublished,
    Failed(String),
}

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    html_url: String,
}

type Version = (u32, u32, u32);

/// Ask GitHub for the newest published release, prereleases included, and
/// compare it with the running build's version.
pub async fn check() -> Outcome {
    let client = match reqwest::Client::builder()
        .user_agent("recko-updater")
        .timeout(std::time::Duration::from_secs(15))
        .build()
    {
        Ok(client) => client,
        Err(err) => return Outcome::Failed(err.to_string()),
    };

    let latest = match self::latest_release(&client).await {
        Ok(latest) => latest,
        Err(CheckError::NotPublished) => return Outcome::Unpublished,
        Err(CheckError::Failed(err)) => return Outcome::Failed(err),
    };

    let Some((version, url)) = latest else {
        return Outcome::Unpublished;
    };

    if version > self::parse_version(SELF_VERSION).unwrap_or((0, 0, 0)) {
        Outcome::Available(url)
    } else {
        Outcome::UpToDate
    }
}

async fn latest_release(client: &reqwest::Client) -> Result<Option<(Version, String)>, CheckError> {
    let url = format!("https://api.github.com/repos/{REPO}/releases?per_page={RELEASES_PER_PAGE}");
    let resp = client
        .get(url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|err| CheckError::Failed(err.to_string()))?;

    if resp.status() == reqwest::StatusCode::NOT_FOUND {
        return Err(CheckError::NotPublished);
    }

    if !resp.status().is_success() {
        return Err(CheckError::Failed(format!("GitHub API returned {}", resp.status())));
    }

    let releases: Vec<Release> = resp
        .json()
        .await
        .map_err(|err| CheckError::Failed(err.to_string()))?;

    Ok(releases
        .into_iter()
        .filter_map(|release| {
            let version = self::parse_version(&release.tag_name)?;
            Some((version, release.html_url))
        })
        .max_by_key(|(version, _)| *version))
}

/// `v1.2.3` (or a bare `1.2.3`, with an optional suffix) as a comparable triple.
fn parse_version(tag: &str) -> Option<Version> {
    let tag = tag.strip_prefix('v').unwrap_or(tag);
    let mut parts = tag.split('.');
    let number = |part: &str| -> Option<u32> { part.split(['-', '+']).next()?.parse().ok() };

    let major = number(parts.next()?)?;
    let minor = number(parts.next()?)?;
    let patch = number(parts.next()?)?;

    Some((major, minor, patch))
}

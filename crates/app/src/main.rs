#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::path::PathBuf;

use clap::Parser;
use repose_core::runtime::Scheduler;
use repose_core::{Modifier, RenderContext, UnitExt, View};
use repose_ui::{Column, Text, ViewExt};
use tracing_subscriber::EnvFilter;

mod banner;
mod cache;
mod config;
mod game;
mod keybinds;
mod launcher;
mod library;
mod library_disc;
mod theme;
mod update;
mod widgets;

#[derive(Parser, Debug, Clone)]
#[command(version, about = "Recko: A humble GameCube/Wii emulator")]
struct Args {
    #[arg(
        long,
        default_value_t = false,
        requires = "console_files",
        help = "Use Starlet LLE instead of HLE"
    )]
    starlet_lle: bool,

    #[command(flatten)]
    console: Option<recko::ConsoleFiles>,

    #[arg(long)]
    gcn: Option<PathBuf>,
    #[arg(long)]
    wii: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    if tracing::level_filters::STATIC_MAX_LEVEL != tracing::level_filters::LevelFilter::OFF {
        tracing_subscriber::fmt()
            .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")))
            .init();
    }

    let args = Args::parse();
    let _ = (&args.gcn, &args.wii, &args.console, args.starlet_lle);

    let config = repose_platform::AppConfig {
        common: repose_platform::ReposeOptions::default(),
        window_title: "Recko".into(),
        window_size: (960, 720),
        fullscreen: false,
        enable_inspector: false,
    };

    let root = move |_sched: &mut Scheduler, _ctx: &RenderContext| -> View {
        Column(Modifier::new().padding(16.dp())).child(Text("Recko".to_string()))
    };

    repose_platform::run_desktop_app_with_config(root, config)?;
    Ok(())
}

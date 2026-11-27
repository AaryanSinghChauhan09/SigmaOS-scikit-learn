#![forbid(unsafe_code)]
use clap::{Parser, Subcommand};
#[derive(Parser)]
#[command(name = "sigmaos-scikit-learn", about = "SigmaOS scikit-learn pipeline manager")]
struct Cli { #[command(subcommand)] cmd: Commands }
#[derive(Subcommand)]
enum Commands { List, Status }
fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::List   => println!("sigmaos-scikit-learn: no entries configured."),
        Commands::Status => println!("sigmaos-scikit-learn: ready."),
    }
}

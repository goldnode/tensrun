//! # tensrun
//!
//! Run language models on your own machine: chat in the terminal, answer one prompt for a script, serve the
//! OpenAI-compatible API to other programs, and make embeddings or rerank documents. tensrun reads the model file
//! and runs it in its own process; with `--api` it asks a server instead, and with `--keep` a background server of
//! its own that holds the model between runs.
//!
//! This file only wires the parts together: parse the command line, run the command, print the
//! result, and turn errors into a message and an exit code. The work is done in the libraries: tenslib (models),
//! tensmem (memory), tenstag (finding models on this machine) and tensserve (the server); see their crate
//! documentation.
//!
//! ## Exit codes
//!
//! | code | meaning |
//! |---|---|
//! | 0 | success |
//! | 1 | the command failed (the message says why) |
//! | 2 | the command line was wrong (printed by clap) |
//!
//! ## Status
//!
//! The model families tensrun runs, on the CPU and on NVIDIA GPUs, are listed in the README's "What it runs"
//! section, the one place kept current, and its speed in "Alternatives". `inspect` reads GGUF, safetensors and
//! Hugging Face directories; `devices` lists the CPU and the GPUs.
//!
//! The program has no `unsafe` code, and may not have any (`forbid`): what needs it is in tenslib and tensmem.

#![forbid(unsafe_code)]

mod cli;
mod devices;
mod embed;
mod inspect;
mod keep;
mod kernel_notice;
mod learning;
mod loading;
mod logging;
mod models;
mod open;
mod remote;
mod repl;
mod rerank;
mod run;
mod serve;
mod start;
mod style;
mod target;

use std::process::ExitCode;

use clap::Parser;
use tenslib::session::Session;

use cli::{Cli, Command};

fn chat(args: &cli::ChatArgs) -> Result<(), String> {
    let show = !logging::quiet();
    // With a server (--api), or a model kept loaded in the background (--keep): the chat is its client.
    if let Some(url) = &args.api.api {
        let client = target::Target::Remote(target::client(url, args.api.api_key.as_deref()));
        return remote::run(
            &client,
            args.model().unwrap_or_default(),
            &args.session,
            args.system.as_deref(),
            args.max_tokens,
        );
    }
    if let Some(keep) = &args.api.keep {
        let name = match args.model() {
            Some(name) => name.to_string(),
            None => match models::pick_for_chat()? {
                Some(id) => id,
                None => return Ok(()),
            },
        };
        let (client, model) = keep::connect(&name, &args.session, serve::parse_duration(keep)?, show)?;
        return remote::run(
            &target::Target::Remote(client),
            &model,
            &args.session,
            args.system.as_deref(),
            args.max_tokens,
        );
    }
    // No model named: chosen from the list, where there is a person to choose: before anything else is
    // asked of them.
    let name = match args.model() {
        Some(name) => name.to_string(),
        None => match models::pick_for_chat()? {
            Some(id) => id,
            None => return Ok(()),
        },
    };
    let opener = open::Opener::new(&args.session)?;
    // Opens the model `name` names with these settings, saying how its loading goes; used again when the person
    // changes model in the chat (`/model <name>`, which has resolved the name already: `resolved`).
    let open = |name: &str, resolved: Option<repl::Resolved>| -> Result<(Session, repl::About), String> {
        let (mut session, about) = opener.open(name, resolved, show)?;
        if let Some(system) = &args.system {
            session.set_system(Some(system));
        }
        Ok((session, about))
    };
    let (session, about) = open(&name, None)?;
    repl::run(session, about, args.max_tokens, &open)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(message) =
        style::init(&cli.color).and_then(|()| logging::init(cli.verbose, cli.log_level.as_deref(), cli.quiet))
    {
        eprintln!("{} {message}", style::error("tensrun:"));
        return ExitCode::FAILURE;
    }
    let result: Result<String, String> = match &cli.command {
        Command::Inspect(args) => models::resolve(args.model(), false, models::INSPECT_FORMATS, models::ANY_KIND)
            .and_then(|path| inspect::run(&path, args, &open::read_options(&args.read)).map_err(|e| e.to_string())),
        Command::Models(args) if args.add.is_some() || args.remove.is_some() || args.defaults.is_some() => {
            models::change_stores(args)
        }
        Command::Models(args) => models::list(&args.words, cli.verbose > 0),
        Command::Pull(args) => models::pull(args.model()),
        Command::Devices => Ok(devices::run()),
        Command::Run(args) => run::run(args, cli.verbose > 0).map(|()| String::new()),
        Command::Serve(args) => serve::serve(args).map(|()| String::new()),
        Command::Embed(args) => embed::embed(args, cli.verbose > 0).map(|()| String::new()),
        Command::Rerank(args) => rerank::rerank(args, cli.verbose > 0).map(|()| String::new()),
        Command::Ps => keep::ps(),
        Command::Stop(args) => keep::stop(args.model.as_deref(), args.all),
        Command::Cache(args) => open::cache_command(args.action.as_deref()),
        Command::Start(args) => start::choose(args.check).and_then(|name| match name {
            Some(name) => chat(&cli::ChatArgs::of(&name)).map(|()| String::new()),
            None => Ok(String::new()),
        }),
        Command::Chat(args) => chat(args).map(|()| String::new()),
    };
    match result {
        Ok(report) => {
            print!("{report}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("{} {message}", style::error("tensrun:"));
            ExitCode::FAILURE
        }
    }
}

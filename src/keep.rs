//! # Models kept loaded: `--keep`, `tensrun ps`, `tensrun stop`
//!
//! Loading a model takes seconds; a script that asks ten questions should pay for it once. With `--keep <time>`,
//! `run` and `chat` do not load the model themselves: they talk to a background `tensrun serve` that holds it,
//! starting one if none is there, and that server leaves by itself when no request has come for the time given.
//!
//! ```text
//!   tensrun run --keep 10m -m qwen3 "..."
//!     | the key: the model's file and the settings that decide how it runs
//!     +- <dir>/<key>.sock answers? -- yes --> ask it
//!     +- no: start `tensrun serve -m ... --socket <dir>/<key>.sock --idle-exit 10m --allow-stop`
//!            in the background (its output in <dir>/<key>.log); show its loading as it says how far it has
//!            got (`/tensrun/v1/info`), until the model has loaded (30 minutes at most); ask it
//! ```
//!
//! The server is given the model this run found (its file, or its id where a store names its parts), so that a model
//! the person chose from a list is the server's too; requests name it as the server lists it.
//!
//! The directory is `$XDG_RUNTIME_DIR/tensrun`, else `tensrun-<user>` in the temporary directory (the user's number
//! where the environment names no user), and is the user's alone: owned by the user, mode 0700; each socket too
//! (0600). The servers listen nowhere else.
//!
//! **Why a server started first, and not the chat's own process left behind:** a process that holds a GPU cannot
//! be forked (the driver's state does not survive it), so the model cannot be handed from a finished chat to a
//! process that outlives it. The server is therefore started before the model is loaded, and the chat is its
//! client from the beginning. The same engine answers either way, so the replies are the same.
//!
//! **One server per model and settings.** Two runs with the same model, device, mode, context and the other
//! settings that are fixed when a model loads share a server; a different mode or context starts another.
//! Sampling options travel with each request, so they do not. The idle time is the first run's: a later `--keep`
//! with another time uses the server as it is.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::Value;
use sha2::{Digest, Sha256};
use tensapi::client::Client;

use crate::cli::SessionArgs;
use crate::{models, style};

/// The directory of the background servers' sockets and logs, made if missing, for this user alone.
///
/// # Errors
///
/// A message for the user when it cannot be made, or is open to others.
pub fn dir() -> Result<PathBuf, String> {
    let dir = match std::env::var_os("XDG_RUNTIME_DIR").filter(|d| !d.is_empty()) {
        Some(runtime) => PathBuf::from(runtime).join("tensrun"),
        None => {
            let temp = std::env::temp_dir();
            // With no user name in the environment, the user's number: a name another user cannot have.
            let user = match std::env::var("USER").or_else(|_| std::env::var("LOGNAME")) {
                Ok(user) if !user.is_empty() && !user.contains(['/', '\\']) => user,
                _ => own_uid(&temp)
                    .map_or_else(|e| Err(format!("{}: {e}", temp.display())), |uid| Ok(uid.to_string()))?,
            };
            temp.join(format!("tensrun-{user}"))
        }
    };
    private_dir(&dir)?;
    Ok(dir)
}

/// The number of the user this program runs as: the owner of a file it makes in `folder` (and removes again). The
/// standard library has no call that gives it, and a file made is owned by the user who makes it.
#[cfg(unix)]
fn own_uid(folder: &Path) -> std::io::Result<u32> {
    use std::os::unix::fs::MetadataExt;
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    let probe = folder.join(format!(".tensrun-owner-{}-{nanos}", std::process::id()));
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&probe)?;
    let uid = file.metadata().map(|m| m.uid());
    drop(file);
    let _ = std::fs::remove_file(&probe);
    uid
}

#[cfg(not(unix))]
fn own_uid(_: &Path) -> std::io::Result<u32> {
    Err(std::io::Error::other("this system has no user numbers"))
}

/// Makes `dir` if it is missing, for this user alone; an existing one must be this user's and closed to others
/// already.
#[cfg(unix)]
fn private_dir(dir: &Path) -> Result<(), String> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    let failed = |e: std::io::Error| format!("{}: {e}", dir.display());
    if !dir.is_dir() {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir).map_err(failed)?;
    }
    let metadata = std::fs::metadata(dir).map_err(failed)?;
    // A file made in it is this user's: the directory must be too. (Making one fails in another user's 0700
    // directory, which is refused all the same.)
    let me = own_uid(dir).map_err(|e| format!("{} cannot be used: {e}", dir.display()))?;
    if metadata.uid() != me {
        return Err(format!(
            "{} belongs to another user (number {}, not {me}): it must be this user's alone",
            dir.display(),
            metadata.uid()
        ));
    }
    let mode = metadata.permissions().mode();
    if mode & 0o077 != 0 {
        // Someone else's directory under a name of ours, or one opened up since: sockets there are not private.
        return Err(format!(
            "{} is open to other users (mode {:o}): it must be this user's alone (0700)",
            dir.display(),
            mode & 0o777
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
fn private_dir(dir: &Path) -> Result<(), String> {
    Err(format!("{}: models are kept loaded over a Unix socket, which this system does not have", dir.display()))
}

/// The options of `args` that are fixed when a model loads, as the command line of a `tensrun serve` holding it.
/// Sampling options with a field in the API are left out (they travel with each request); `--top-n-sigma` and
/// `--dynatemp-range`, which have none, stay. Files are named from the root, as the server may start elsewhere.
fn session_flags(args: &SessionArgs) -> Vec<String> {
    let mut flags = vec!["--device".to_string(), args.device.clone(), "--mode".to_string(), args.mode.clone()];
    let mut add = |flag: &str, value: Option<String>| {
        if let Some(value) = value {
            flags.extend([flag.to_string(), value]);
        }
    };
    add("--gpu-memory", args.gpu_memory.map(|g| g.to_string()));
    // Passed only where given: the server then takes the same default.
    add("--expert-store", Some(args.expert_store.clone()).filter(|v| v != "auto"));
    // A draft given by its path is named from the root; one given by a name is resolved by the server, downloaded
    // there where this run may download.
    add("--draft", args.draft.as_deref().map(given));
    if args.draft.is_some() {
        add("--draft-max", Some(args.draft_max.to_string()));
    }
    add("--lookup", Some(args.lookup.to_string()));
    add("--mtp", args.mtp.map(|n| n.to_string()));
    add("--cache-type-k", args.cache_type_k.clone());
    add("--cache-type-v", args.cache_type_v.clone());
    // A full path: the server started in the background may run elsewhere.
    add(
        "--draft-table",
        args.draft_table.clone().map(|t| match std::fs::canonicalize(&t) {
            Ok(full) if t != "off" => full.display().to_string(),
            _ => t,
        }),
    );
    // Passed where it is not the default, so that a server started without it is the same server.
    add("--prompt-cache-disk", (args.prompt_cache_disk != 10.0).then(|| args.prompt_cache_disk.to_string()));
    add("--threads", args.threads.map(|t| t.to_string()));
    add("--threads-batch", args.threads_batch.map(|t| t.to_string()));
    add("--ctx", args.ctx.map(|c| c.to_string()));
    // A relative path would be read from wherever the server was started.
    add("--chat-template", args.chat_template.as_ref().map(|p| absolute(p).to_string_lossy().into_owned()));
    add("--mmproj", args.mmproj.as_ref().map(|p| absolute(p).to_string_lossy().into_owned()));
    add("--top-n-sigma", args.top_n_sigma.map(|v| v.to_string()));
    add("--dynatemp-range", args.dynatemp_range.map(|v| v.to_string()));
    if args.read.lenient {
        flags.push("--lenient".to_string());
    }
    // The decision this run made (asked, or the config file's, or the flags'), given as such: the server is started
    // without a terminal and would not ask.
    flags.push(if crate::learning::decide(args) { "--learn" } else { "--no-learn" }.to_string());
    if args.download && args.draft.is_some() {
        flags.push("--download".to_string());
    }
    flags
}

fn absolute(path: &Path) -> PathBuf {
    path.canonicalize().or_else(|_| std::path::absolute(path)).unwrap_or_else(|_| path.to_path_buf())
}

/// A model as the person named it, for a server that may start elsewhere: a path that exists from the root, with
/// its links as they are (the name the person gave is the name the server shows); any other name as it is.
fn given(name: &str) -> String {
    match std::path::absolute(name) {
        Ok(path) if Path::new(name).exists() => path.to_string_lossy().into_owned(),
        _ => name.to_string(),
    }
}

/// The name of the server for the model at `path` (with its `parts`) run with `flags`: 16 hexadecimal digits of
/// a hash of them, the same for every run that would load the same model the same way.
fn key(path: &Path, parts: &[PathBuf], flags: &[String]) -> String {
    let mut hash = Sha256::new();
    for text in std::iter::once(absolute(path)).chain(parts.iter().map(|p| absolute(p))) {
        hash.update(text.to_string_lossy().as_bytes());
        hash.update([0]);
    }
    for flag in flags {
        hash.update(flag.as_bytes());
        hash.update([0]);
    }
    hash.finalize().iter().take(8).map(|byte| format!("{byte:02x}")).collect()
}

/// What the server on `socket` says of itself (`/tensrun/v1/info`); `None` when none answers there.
fn state(socket: &Path) -> Option<Value> {
    if !socket.exists() {
        return None;
    }
    Client::unix(socket).get::<Value>("/tensrun/v1/info").ok()
}

/// How long a run waits for a background server it did not start to answer again, while it loads: one that
/// answers nothing for this long has ended or hangs.
const SILENT_FOR: Duration = Duration::from_secs(30);

/// The longest a run waits for a background server to load its model: far more than the largest model takes to
/// load from a slow disk.
const LOAD_AT_MOST: Duration = Duration::from_secs(30 * 60);

/// Whether a server's account of itself (`/tensrun/v1/info`) says its model has loaded: it is loading nothing, and
/// names its model, or is answering a request now (`"busy": true`, which only a loaded model is).
fn loaded(info: &Value) -> bool {
    info["loading"].is_null() && (info["model"].is_string() || info["busy"] == true)
}

/// The background server that holds the model `name` names, run as `args` say: the one already there, or a new
/// one started now and waited for, which leaves when idle for `keep`. With `show`, says what it is doing. Returns a
/// client of it, and the model's name for requests to it (its id there).
///
/// # Errors
///
/// A message for the user: the model not found, the server not started, ended while loading (with what it said),
/// silent for [`SILENT_FOR`], or not loaded in [`LOAD_AT_MOST`].
pub fn connect(name: &str, args: &SessionArgs, keep: Duration, show: bool) -> Result<(Client, String), String> {
    let (id, path, parts) = models::resolve_found(name, args.download, models::CHAT_FORMATS, models::CHAT_KINDS)?;
    let flags = session_flags(args);
    let dir = dir()?;
    let key = key(&path, &parts, &flags);
    let (socket, log) = (dir.join(format!("{key}.sock")), dir.join(format!("{key}.log")));
    // A server that answers is there already; it may still be loading (another run started it a moment ago).
    let mut child = None;
    if state(&socket).is_none() {
        // The server is given the model this run found, so that it finds the same one without asking (the person
        // may have chosen it from a list): a path given as such, else the file found, else (a model in parts that
        // a store names, such as Ollama's) its id.
        let model = match (Path::new(name).exists(), parts.is_empty(), id) {
            (true, _, _) => given(name),
            (false, true, _) | (false, false, None) => absolute_lexical(&path),
            (false, false, Some(id)) => id,
        };
        let exe = std::env::current_exe().map_err(|e| format!("cannot find tensrun's own program: {e}"))?;
        let output = std::fs::File::create(&log).map_err(|e| format!("{}: {e}", log.display()))?;
        let mut command = std::process::Command::new(exe);
        command
            .args(["--color", "never", "serve", "-m", &model, "--allow-stop", "--socket"])
            .arg(&socket)
            .args(["--idle-exit", &format!("{}s", keep.as_secs_f64())])
            .args(&flags)
            .stdin(std::process::Stdio::null())
            .stdout(output.try_clone().map_err(|e| e.to_string())?)
            .stderr(output);
        background(&mut command);
        child = Some(command.spawn().map_err(|e| format!("cannot start the background server: {e}"))?);
        if show {
            let starting = format!("Starting a background server for {name} (it leaves when idle for {})", time(keep));
            eprintln!("{}", style::dim(&starting));
        }
    }
    // Until the model has loaded: the server's account of its loading, shown as a loading here would be. A server
    // listens before its model starts loading, and says then that it has none.
    let mut display = None;
    let (started, mut answered) = (Instant::now(), Instant::now());
    let fail = |display: &Option<crate::loading::Display>, why: String| {
        if let Some(display) = display {
            display.finish(false);
        }
        Err(why)
    };
    let info = loop {
        let info = state(&socket);
        if info.is_some() {
            answered = Instant::now();
        }
        match info {
            Some(info) if loaded(&info) => break info,
            Some(info) if show && !info["loading"].is_null() => {
                let display = display.get_or_insert_with(|| crate::loading::Display::new(name, args.draft.as_deref()));
                let loading = &info["loading"];
                let device = |text: &Value| text.as_str().and_then(|t| t.parse::<tensmem::DeviceId>().ok());
                let loaded = loading["loaded"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|pair| Some((device(&pair[0])?, pair[1].as_u64()?)))
                    .collect();
                if let Some(now) = device(&loading["now"]) {
                    let (done, total) = (loading["done"].as_u64().unwrap_or(0), loading["total"].as_u64().unwrap_or(0));
                    display.seen(loading["draft"] == true, now, loaded, done, total);
                }
            }
            _ => {}
        }
        if let Some(Ok(Some(status))) = child.as_mut().map(|c| c.try_wait()) {
            let said = std::fs::read_to_string(&log).unwrap_or_default();
            let said = said.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("it said nothing").to_string();
            return fail(&display, format!("the background server did not start ({status}): {said}"));
        }
        if child.is_none() && answered.elapsed() >= SILENT_FOR {
            let why = format!(
                "the background server for {name} ({}) has not answered for {}: `tensrun stop` ends it",
                socket.display(),
                time(SILENT_FOR)
            );
            return fail(&display, why);
        }
        if started.elapsed() >= LOAD_AT_MOST {
            let why = format!(
                "the background server has not loaded {name} in {} (its output is in {}); `tensrun stop` ends it",
                time(LOAD_AT_MOST),
                log.display()
            );
            return fail(&display, why);
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    if let Some(display) = &display {
        // The last steps may have passed between two looks: the server says what went where in the end.
        let device = |text: &Value| text.as_str().and_then(|t| t.parse::<tensmem::DeviceId>().ok());
        let loaded: Vec<(tensmem::DeviceId, u64)> = (info["loaded"].as_array().into_iter().flatten())
            .filter_map(|pair| Some((device(&pair[0])?, pair[1].as_u64()?)))
            .collect();
        if let Some(&(last, _)) = loaded.last() {
            let total = loaded.iter().map(|(_, bytes)| bytes).sum();
            display.seen(false, last, loaded, total, total);
        }
        display.finish(true);
    }
    if show && (display.is_some() || child.is_some()) {
        for warning in info["warnings"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            eprintln!("{} {warning}", style::warning());
        }
        let text = |key: &str| info[key].as_str().unwrap_or("?").to_string();
        let summary = format!(
            "{}: {} layers, width {}, context {} tokens, on {}, {} mode",
            text("architecture"),
            info["layers"],
            info["width"],
            info["context"],
            text("device"),
            text("mode")
        );
        eprintln!("{}", style::dim(&summary));
    }
    // The server names the model as it lists it, whatever name this run was given.
    let model = info["model"].as_str().map_or_else(|| crate::run::model_id(name), str::to_string);
    Ok((Client::unix(socket), model))
}

/// `path` from the root, without resolving its links (a store's file is named as the store names it).
fn absolute_lexical(path: &Path) -> String {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()).to_string_lossy().into_owned()
}

/// Makes `command` a process of its own group, so that a Ctrl-C at the terminal (sent to the foreground group)
/// and the shell's hang-up of its jobs do not reach it.
#[cfg(unix)]
fn background(command: &mut std::process::Command) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
}

#[cfg(not(unix))]
fn background(_: &mut std::process::Command) {}

/// A time for a person: `90 s`, `10 min`, `2 h`.
fn time(duration: Duration) -> String {
    let seconds = duration.as_secs_f64();
    if seconds < 120.0 {
        format!("{seconds:.0} s")
    } else if seconds < 7200.0 {
        format!("{:.0} min", seconds / 60.0)
    } else {
        format!("{:.1} h", seconds / 3600.0)
    }
}

/// The background servers that answer now: each one's socket and what it says of itself (`/tensrun/v1/info`). A
/// socket no server answers on is a dead server's, and is removed with its log.
fn servers() -> Result<Vec<(PathBuf, Value)>, String> {
    let dir = dir()?;
    let mut found = Vec::new();
    let mut sockets: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension().is_some_and(|e| e == "sock"))
        .collect();
    sockets.sort();
    for socket in sockets {
        match Client::unix(&socket).get::<Value>("/tensrun/v1/info") {
            Ok(info) => found.push((socket, info)),
            Err(_) => {
                let _ = std::fs::remove_file(&socket);
                let _ = std::fs::remove_file(socket.with_extension("log"));
            }
        }
    }
    Ok(found)
}

/// Runs `tensrun ps`: the models kept loaded, with where each runs, its memory and how long until it leaves.
///
/// # Errors
///
/// A message for the user when the servers' directory cannot be read.
pub fn ps() -> Result<String, String> {
    let servers = servers()?;
    if servers.is_empty() {
        return Ok("no models are kept loaded (run or chat with --keep <time> keeps one)\n".to_string());
    }
    let gib = |value: &Value| value.as_u64().unwrap_or(0) as f64 / (1u64 << 30) as f64;
    let mut rows = vec![["model", "runs on", "mode", "context", "memory", "leaves in"].map(str::to_string)];
    for (_, info) in &servers {
        let memory = &info["memory"]["model"];
        let (gpu, cpu) = (gib(&memory["weights_gpu"]), gib(&memory["weights_cpu"]));
        let cache = gib(&memory["cache"]);
        let memory = match (gpu > 0.0, cpu > 0.0) {
            (true, true) => format!(
                "{:.1} GiB GPU, {cpu:.1} GiB CPU",
                gpu + if memory["cache_on_gpu"] == true { cache } else { 0.0 }
            ),
            (true, false) => format!("{:.1} GiB GPU", gpu + cache),
            _ => format!("{:.1} GiB CPU", cpu + cache),
        };
        let server = &info["server"];
        let leaves = match (server["idle_exit_seconds"].as_f64(), server["in_flight"].as_u64()) {
            (_, Some(n)) if n > 0 => "answering".to_string(),
            (Some(exit), _) => {
                time(Duration::from_secs_f64((exit - server["idle_seconds"].as_f64().unwrap_or(0.0)).max(0.0)))
            }
            (None, _) => "never".to_string(),
        };
        rows.push([
            info["model"].as_str().unwrap_or("?").to_string(),
            info["device"].as_str().unwrap_or("?").split(" (").next().unwrap_or("?").to_string(),
            info["mode"].as_str().unwrap_or("?").to_string(),
            format!("{} of {}", info["context_used"], info["context"]),
            memory,
            leaves,
        ]);
    }
    let widths: Vec<usize> = (0..6).map(|i| rows.iter().map(|r| r[i].len()).max().unwrap_or(0)).collect();
    let mut out = String::new();
    for row in rows {
        let line: Vec<String> = row.iter().zip(&widths).map(|(cell, width)| format!("{cell:width$}")).collect();
        let _ = writeln!(out, "{}", line.join("  ").trim_end());
    }
    Ok(out)
}

/// Runs `tensrun stop`: ends the background server of `model` (its name as `tensrun ps` shows it, or a part of
/// it), every one with `all`, or the only one when neither is given.
///
/// # Errors
///
/// A message for the user: nothing to stop, or no way to tell which.
pub fn stop(model: Option<&str>, all: bool) -> Result<String, String> {
    let servers = servers()?;
    let name = |info: &Value| info["model"].as_str().unwrap_or("?").to_string();
    let chosen: Vec<&(PathBuf, Value)> = match model {
        _ if all => servers.iter().collect(),
        Some(model) => {
            let id = crate::run::model_id(model);
            servers.iter().filter(|(_, info)| name(info) == id || name(info).contains(model)).collect()
        }
        None if servers.len() == 1 => servers.iter().collect(),
        None if servers.is_empty() => Vec::new(),
        None => {
            let names: Vec<String> = servers.iter().map(|(_, info)| name(info)).collect();
            return Err(format!(
                "{} models are kept loaded ({}): name one with -m, or stop them all with --all",
                names.len(),
                names.join(", ")
            ));
        }
    };
    if chosen.is_empty() {
        return Ok(match model {
            Some(model) => format!("no kept model matches {model:?} (tensrun ps lists them)\n"),
            None => "no models are kept loaded\n".to_string(),
        });
    }
    let mut out = String::new();
    for (socket, info) in chosen {
        match Client::unix(socket).post::<Value>("/tensrun/v1/stop", &serde_json::json!({})) {
            Ok(_) => {
                let _ = writeln!(out, "stopped {}", name(info));
            }
            Err(e) => return Err(format!("{} could not be stopped: {e}", name(info))),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn session(arguments: &[&str]) -> SessionArgs {
        let mut line = vec!["tensrun", "serve"];
        line.extend(arguments);
        match crate::cli::Cli::parse_from(line).command {
            crate::cli::Command::Serve(args) => args.session,
            _ => unreachable!(),
        }
    }

    /// The same model run the same way has the same key, whatever the sampling options; another mode, context or
    /// model has another.
    #[test]
    fn a_servers_key_follows_the_model_and_how_it_runs() {
        let path = Path::new("/models/a.gguf");
        let k = |arguments: &[&str]| key(path, &[], &session_flags(&session(arguments)));
        let base = k(&["-m", "a"]);
        assert_eq!(base.len(), 16);
        assert_eq!(base, k(&["-m", "a", "--temp", "0.2", "--seed", "7", "--top-k", "5"]));
        assert_ne!(base, k(&["-m", "a", "--mode", "exact"]));
        assert_ne!(base, k(&["-m", "a", "--ctx", "4096"]));
        assert_ne!(base, k(&["-m", "a", "--device", "cpu"]));
        assert_ne!(base, k(&["-m", "a", "--top-n-sigma", "1.5"]));
        assert_ne!(base, k(&["-m", "a", "--cache-type-k", "q8_0"]));
        assert_ne!(base, k(&["-m", "a", "--cache-type-v", "q4_0"]));
        assert_ne!(base, k(&["-m", "a", "--lookup", "0"]));
        assert_ne!(base, key(Path::new("/models/b.gguf"), &[], &session_flags(&session(&["-m", "a"]))));
        assert_ne!(base, key(path, &[PathBuf::from("/models/a2.gguf")], &session_flags(&session(&["-m", "a"]))));
        // The flags are a command line `tensrun serve` takes.
        let flags = session_flags(&session(&[
            "-m",
            "a",
            "--ctx",
            "4096",
            "--gpu-memory",
            "3.5",
            "--lenient",
            "--threads",
            "4",
        ]));
        assert_eq!(
            flags,
            [
                "--device",
                "auto",
                "--mode",
                "fast",
                "--gpu-memory",
                "3.5",
                "--lookup",
                &tenslib::session::LOOKUP_TOKENS.to_string(),
                // The cache types are passed only where given: the server then takes the same default.
                "--threads",
                "4",
                "--ctx",
                "4096",
                "--lenient",
                // This run's decision about learning, given as such (it comes from this machine's config file when
                // no flag says).
                if crate::learning::decide(&session(&["-m", "a"])) { "--learn" } else { "--no-learn" },
            ]
        );
        let again = session(&[&["-m", "a"][..], &flags.iter().map(String::as_str).collect::<Vec<_>>()[..]].concat());
        assert_eq!(session_flags(&again), flags);
        // A draft, a template and a projector given by their paths are named from the root; a draft given by a name
        // is passed as it is, with --download where this run may download.
        let here = std::env::current_dir().unwrap();
        let flags = session_flags(&session(&["-m", "a", "--draft", "Cargo.toml", "--mmproj", "Cargo.toml"]));
        let after = |flag: &str| flags[flags.iter().position(|f| f == flag).unwrap() + 1].clone();
        assert_eq!(Path::new(&after("--draft")), here.join("Cargo.toml"));
        assert!(Path::new(&after("--mmproj")).is_absolute());
        let flags = session_flags(&session(&["-m", "a", "--draft", "org/drafter", "--download"]));
        assert!(flags.windows(2).any(|w| w == ["--draft", "org/drafter"]), "{flags:?}");
        assert!(flags.contains(&"--download".to_string()));
        assert!(!session_flags(&session(&["-m", "a", "--download"])).contains(&"--download".to_string()));
    }

    /// A server counts as ready once it names its model, or is answering with it; not while it loads, nor while it
    /// has none yet.
    #[test]
    fn a_server_is_ready_once_its_model_is_there() {
        use serde_json::json;
        assert!(loaded(&json!({"model": "qwen3", "layers": 28})));
        assert!(loaded(&json!({"model": "qwen3", "busy": true})));
        assert!(loaded(&json!({"busy": true})));
        assert!(!loaded(&json!({"model": null, "models": 3, "models_in_memory": []})));
        assert!(!loaded(&json!({"model": "qwen3", "loading": {"done": 1, "total": 2}})));
        assert!(!loaded(&json!({"model": null, "busy": false})));
    }

    /// The servers' directory is made for this user alone; one open to others, or not this user's, is refused.
    #[cfg(unix)]
    #[test]
    fn the_servers_directory_is_this_users_alone() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let dir = std::env::temp_dir().join(format!("tensrun-keep-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        private_dir(&dir).unwrap();
        let metadata = std::fs::metadata(&dir).unwrap();
        assert_eq!(metadata.permissions().mode() & 0o777, 0o700);
        assert_eq!(own_uid(&dir).unwrap(), metadata.uid());
        // Nothing is left behind by the check of its owner.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o750)).unwrap();
        assert!(private_dir(&dir).unwrap_err().contains("open to other users"));
        let _ = std::fs::remove_dir_all(&dir);
        // The root directory is no user's own (and the superuser's is open to others).
        assert!(private_dir(Path::new("/")).is_err());
    }

    #[test]
    fn times_are_said_for_a_person() {
        assert_eq!(time(Duration::from_secs(90)), "90 s");
        assert_eq!(time(Duration::from_secs(600)), "10 min");
        assert_eq!(time(Duration::from_secs(3 * 3600)), "3.0 h");
    }
}

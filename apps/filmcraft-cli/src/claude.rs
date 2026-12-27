//! FilmCraft Plus: let Claude (the Claude desktop app) drive the running FilmCraft.
//!
//! * `filmcraft-cli mcp --app` is an MCP server that starts the desktop app itself, the first
//!   time a tool is used, with a control port and a fresh credential only the two of them know.
//! * `filmcraft-cli connect-claude` enters that server into the Claude desktop app's list of
//!   local MCP servers (`claude_desktop_config.json`), keeping what is already there.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

/// The name FilmCraft has in the Claude desktop app's server list.
pub const SERVER_NAME: &str = "filmcraft";

/// 64 hex characters of randomness for `FILMCRAFT_CONTROL_TOKEN`.
pub fn token() -> String {
    use std::hash::{BuildHasher, Hasher};
    use std::io::Read;
    let mut bytes = [0u8; 32];
    // the system's generator where it is a file; elsewhere (Windows) the randomly keyed hasher
    // std seeds from the system's generator, keyed anew for each state
    let from_file = std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut bytes)).is_ok();
    if !from_file {
        for (i, chunk) in bytes.chunks_mut(8).enumerate() {
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_usize(i);
            h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
            h.write_u32(std::process::id());
            for (b, v) in chunk.iter_mut().zip(h.finish().to_le_bytes()) {
                *b = v;
            }
        }
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A loopback port nothing listens on right now.
pub fn free_port() -> Result<u16, String> {
    let l = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| format!("no free port: {e}"))?;
    l.local_addr().map(|a| a.port()).map_err(|e| format!("no free port: {e}"))
}

/// The desktop app next to this program (`FILMCRAFT_APP` names another one).
pub fn app_binary() -> Result<PathBuf, String> {
    if let Some(p) = std::env::var_os("FILMCRAFT_APP").map(PathBuf::from) {
        return if p.is_file() { Ok(p) } else { Err(format!("FILMCRAFT_APP is not a file: {}", p.display())) };
    }
    let me = std::env::current_exe().map_err(|e| format!("cannot find this program: {e}"))?;
    let dir = me.parent().ok_or("this program has no folder")?;
    // in FilmCraft.app/Contents/MacOS, the Windows ZIP, and a build folder
    ["FilmCraft", "FilmCraft Plus.exe", "filmcraft.exe", "filmcraft"]
        .iter()
        .map(|name| dir.join(name))
        // (on a file system that ignores case, "FilmCraft" must not find this program itself)
        .find(|p| p.is_file() && !same_file(p, &me))
        .ok_or_else(|| format!("the FilmCraft app is not next to {} (set FILMCRAFT_APP to it)", me.display()))
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Start the desktop app with its control server on `port`, the credential in its environment
/// only (never in its arguments, which other programs can read).
pub fn start_app(app: &Path, port: u16, token: &str) -> Result<(), String> {
    use std::process::{Command, Stdio};
    Command::new(app)
        .arg("--control")
        .arg(port.to_string())
        .env("FILMCRAFT_CONTROL_TOKEN", token)
        // this program's stdin and stdout carry MCP: the app must not write into them
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("{}: {e}", app.display()))
}

/// Where the Claude desktop app keeps its local MCP servers.
pub fn config_path() -> Result<PathBuf, String> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    if cfg!(target_os = "macos") {
        return var("HOME").map(|h| h.join("Library/Application Support/Claude/claude_desktop_config.json")).ok_or_else(|| "HOME is not set".into());
    }
    if cfg!(windows) {
        return var("APPDATA").map(|d| d.join("Claude").join("claude_desktop_config.json")).ok_or_else(|| "APPDATA is not set".into());
    }
    var("XDG_CONFIG_HOME")
        .or_else(|| var("HOME").map(|h| h.join(".config")))
        .map(|d| d.join("Claude/claude_desktop_config.json"))
        .ok_or_else(|| "HOME is not set".into())
}

/// The config text with FilmCraft entered (or, with `remove`, taken out), everything else kept.
/// `existing` is the file as it is (`None`: there is none yet). A file that is not a JSON object
/// is an error: it is never replaced.
pub fn merged(existing: Option<&str>, cli: &Path, remove: bool) -> Result<String, String> {
    let mut root = match existing.map(str::trim).filter(|t| !t.is_empty()) {
        None => Map::new(),
        Some(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(m)) => m,
            Ok(_) => return Err("the config file is not a JSON object".into()),
            Err(e) => return Err(format!("the config file is not valid JSON ({e})")),
        },
    };
    let servers = root.entry("mcpServers").or_insert_with(|| Value::Object(Map::new()));
    let Value::Object(servers) = servers else { return Err("`mcpServers` in the config file is not an object".into()) };
    if remove {
        servers.remove(SERVER_NAME);
    } else {
        servers.insert(SERVER_NAME.into(), json!({ "command": cli.to_string_lossy(), "args": ["mcp", "--app"] }));
    }
    serde_json::to_string_pretty(&Value::Object(root)).map(|s| s + "\n").map_err(|e| e.to_string())
}

/// Enter FilmCraft into (or take it out of) the Claude desktop app's config at `path`. The file
/// as it was is kept beside it as `….json.bak`. Returns what was done, for the user.
pub fn register(path: &Path, cli: &Path, remove: bool) -> Result<String, String> {
    let existing = match std::fs::read_to_string(path) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
    };
    if remove && existing.is_none() {
        return Ok(format!("nothing to remove: {} does not exist", path.display()));
    }
    let text = merged(existing.as_deref(), cli, remove).map_err(|e| format!("{}: {e}", path.display()))?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    if let Some(old) = &existing {
        let mut bak = path.as_os_str().to_owned();
        bak.push(".bak");
        std::fs::write(&bak, old).map_err(|e| format!("cannot write the backup {}: {e}", Path::new(&bak).display()))?;
    }
    std::fs::write(path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(if remove {
        format!("FilmCraft was removed from {}. Quit and reopen the Claude app.", path.display())
    } else {
        format!("FilmCraft was added to {}. Quit and reopen the Claude app: FilmCraft then appears among its local MCP servers.", path.display())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_is_64_hex_characters_and_new_each_time() {
        let (a, b) = (token(), token());
        assert_eq!(a.len(), 64);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }

    #[test]
    fn registering_keeps_the_other_servers_and_settings() {
        let before = r#"{"theme": "dark", "mcpServers": {"files": {"command": "npx", "args": ["x"]}}}"#;
        let after: Value =
            serde_json::from_str(&merged(Some(before), Path::new("/Applications/FilmCraft.app/Contents/MacOS/filmcraft-cli"), false).expect("merged"))
                .expect("json");
        assert_eq!(after["theme"], "dark");
        assert_eq!(after["mcpServers"]["files"]["command"], "npx");
        assert_eq!(after["mcpServers"]["filmcraft"]["command"], "/Applications/FilmCraft.app/Contents/MacOS/filmcraft-cli");
        assert_eq!(after["mcpServers"]["filmcraft"]["args"], json!(["mcp", "--app"]));
        // no credential is ever written there
        assert!(!after.to_string().to_lowercase().contains("token"));
        // registering twice changes nothing more; removing takes only FilmCraft out
        let again = merged(Some(&after.to_string()), Path::new("/Applications/FilmCraft.app/Contents/MacOS/filmcraft-cli"), false).expect("merged");
        assert_eq!(serde_json::from_str::<Value>(&again).expect("json"), after);
        let removed: Value = serde_json::from_str(&merged(Some(&again), Path::new("x"), true).expect("merged")).expect("json");
        assert!(removed["mcpServers"].get("filmcraft").is_none());
        assert_eq!(removed["mcpServers"]["files"]["command"], "npx");
    }

    #[test]
    fn a_missing_or_empty_config_becomes_a_new_one_and_a_broken_one_is_left_alone() {
        for existing in [None, Some(""), Some("  \n")] {
            let v: Value = serde_json::from_str(&merged(existing, Path::new("cli"), false).expect("merged")).expect("json");
            assert_eq!(v["mcpServers"]["filmcraft"]["command"], "cli");
        }
        for broken in ["{not json", "[1, 2]", r#"{"mcpServers": 5}"#] {
            assert!(merged(Some(broken), Path::new("cli"), false).is_err(), "{broken}");
        }
    }

    #[test]
    fn register_writes_the_file_and_keeps_a_backup() {
        let dir = std::env::temp_dir().join(format!("filmcraft-claude-{}-{}", std::process::id(), token()));
        let path = dir.join("Claude").join("claude_desktop_config.json");
        // no file yet: created, no backup
        register(&path, Path::new("cli"), false).expect("register");
        assert!(path.is_file() && !dir.join("Claude/claude_desktop_config.json.bak").exists());
        // again: the old file is kept beside it
        std::fs::write(&path, r#"{"mcpServers": {"other": {"command": "o"}}}"#).expect("write");
        register(&path, Path::new("cli"), false).expect("register");
        let bak = std::fs::read_to_string(dir.join("Claude/claude_desktop_config.json.bak")).expect("backup");
        assert!(bak.contains("other") && !bak.contains("filmcraft"));
        let now: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("json");
        assert!(now["mcpServers"]["other"].is_object() && now["mcpServers"]["filmcraft"].is_object());
        // a broken file is not touched
        std::fs::write(&path, "{broken").expect("write");
        assert!(register(&path, Path::new("cli"), false).is_err());
        assert_eq!(std::fs::read_to_string(&path).expect("read"), "{broken");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_free_port_can_be_bound() {
        let port = free_port().expect("port");
        assert!(std::net::TcpListener::bind(("127.0.0.1", port)).is_ok());
    }
}

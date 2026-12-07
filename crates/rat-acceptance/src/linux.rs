use std::{
    env::{args_os, current_exe},
    fs,
    io::{BufReader, Write as _},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Duration,
};

use anyhow::{Context as _, Result, ensure};
use egui_tester::{AppCommand, Application, Button, Drag, Probe, Testbed, WindowQuery, X11Session};
use rat_contract::{ADOPT, GAMBITS, MARK, MARK_NOTE, Observation, PRODUCT_NAME, node, parameter};
use serde_json::{Value, json};

const WAIT: Duration = Duration::from_secs(15);
const BOOT: Duration = Duration::from_secs(35);
const SHEET: &str = "station";
const NODE: &str = "lit";
const NOTE: &str = "Check this rate";
const SIGHT: &str = "xdg/state/rat/sight.toml";
const REVISION: &str = "xdg/data/rat/sandtables/station/revisions/000002.toml";
const PROPOSAL: &str = "xdg/state/rat/gambits/station/calm.toml";
const MODEL: &str = r#"
question "How often does the station light come on?"
lit ~ Bernoulli(p: 0.2)
  gloss "The station light is on"
  because "A first estimate" judgment by agent
points = if lit { 1 } else { 0 }
  gloss "One point when the light is on"
target points
"#;

pub fn run() -> Result<()> {
    let mut args = args_os().skip(1);
    let binary = args
        .next()
        .context("usage: rat-acceptance PATH_TO_GUI [ARTIFACTS]")?;
    if binary == "--rpc" {
        let rat = args.next().context("missing Rat binary")?;
        let name = args.next().context("missing tool name")?;
        let request = args.next().context("missing tool arguments")?;
        return rpc(
            Path::new(&rat),
            name.to_str().context("tool name is not UTF-8")?,
            serde_json::from_str(request.to_str().context("arguments are not UTF-8")?)?,
        );
    }
    let binary = PathBuf::from(binary).canonicalize()?;
    let artifacts = args.next().map(PathBuf::from);
    ensure!(args.next().is_none(), "unexpected acceptance argument");
    let mut builder = Testbed::builder();
    if let Some(path) = artifacts {
        builder = builder.failure_artifacts(path);
    }
    builder.run(|bed| {
        story(bed, &binary).map_err(|error| egui_tester::Error::Verdict {
            detail: format!("{error:#}"),
        })
    })?;
    Ok(())
}

fn story(bed: &Testbed, binary: &Path) -> Result<()> {
    let app = bed.launch(AppCommand::new(binary).witness("probes/first.jsonl"))?;
    let screen = bed.x11_session(&app, WindowQuery::title_exact(PRODUCT_NAME), BOOT)?;
    screen.focus()?;
    let mut probe: Probe<Observation> = app.witness()?.typed();
    probe.wait_surface_presented(&app, BOOT)?;
    probe.wait(&app, WAIT, "the empty workspace", |frame| {
        frame.state.ready && frame.state.open.is_none()
    })?;

    tool(
        bed,
        binary,
        "sandtable.create",
        &json!({"name": SHEET, "source": MODEL, "reason": "Start the station model"}),
    )?;
    probe.wait(&app, WAIT, "the new Sandtable", |frame| {
        frame.state.open.as_deref() == Some(SHEET) && frame.state.revision == Some(1)
    })?;
    click(&mut probe, &app, &screen, &node(NODE))?;
    probe.wait(&app, WAIT, "the selected node", |frame| {
        frame.state.selected.as_deref() == Some(NODE)
    })?;
    click(&mut probe, &app, &screen, MARK_NOTE)?;
    probe.wait(&app, WAIT, "the note editor has focus", |frame| {
        frame.anchor(MARK_NOTE).is_some_and(|anchor| anchor.focused)
    })?;
    let _typed = screen.type_text(NOTE)?;
    click(&mut probe, &app, &screen, MARK)?;
    probe.wait(&app, WAIT, "the saved Mark", |frame| frame.state.marks == 1)?;
    app.wait_until(WAIT, "selection settled in sight.toml", || {
        Ok(bed.read_private_to_string(SIGHT).is_ok_and(|sight| {
            toml::from_str::<toml::Value>(&sight).is_ok_and(|sight| {
                sight
                    .get("sandtables")
                    .and_then(|tables| tables.get(SHEET))
                    .and_then(|table| table.get("selected"))
                    .and_then(toml::Value::as_array)
                    .is_some_and(|nodes| nodes.iter().any(|node| node.as_str() == Some(NODE)))
            })
        }))
    })?;
    let sight = tool(bed, binary, "sight.read", &json!({}))?;
    ensure!(
        sight["open"] == SHEET && sight["sandtables"][SHEET]["selected"] == json!([NODE]),
        "MCP did not read the saved Sight: {sight}"
    );
    ensure!(
        sight["marks"][0]["node"] == NODE && sight["marks"][0]["note"] == NOTE,
        "MCP did not read the Mark: {sight}"
    );

    let target = parameter("p");
    let (x, y) = center(&mut probe, &app, &target)?;
    // A loaded host renders the debug build slowly; the default drag can end
    // before the rail has acquired the press, and no tweak is made.
    let unhurried = Drag {
        press_duration: Duration::from_millis(150),
        steps: 16,
        duration: Duration::from_millis(500),
        ..Drag::default()
    };
    let _drag = screen.drag((x - 20, y), (x + 25, y), unhurried)?;
    probe.wait(&app, WAIT, "a tweak became a Gambit", |frame| {
        frame.state.gambits == 1 && frame.state.active.as_deref() == Some("gambit-1")
    })?;
    click(&mut probe, &app, &screen, GAMBITS)?;
    click(&mut probe, &app, &screen, ADOPT)?;
    probe.wait(&app, WAIT, "adoption became Revision 2", |frame| {
        frame.state.revision == Some(2) && frame.state.active.is_none()
    })?;
    let revision: toml::Value = toml::from_str(&bed.read_private_to_string(REVISION)?)?;
    ensure!(
        revision["author"].as_str() == Some("owner")
            && revision["model"]
                .as_str()
                .is_some_and(|model| !model.contains("p: 0.2)")),
        "adoption did not change the owner's model: {revision}"
    );

    tool(
        bed,
        binary,
        "gambit.propose",
        &json!({
            "sandtable": SHEET, "name": "calm", "description": "Test a dimmer light",
            "ops": ["prior lit ~ Bernoulli(p: 0.1)"]
        }),
    )?;
    probe.wait(&app, WAIT, "the agent proposal", |frame| {
        frame.state.gambits == 1
    })?;
    app.wait_until(WAIT, "the agent Gambit on disk", || {
        Ok(bed
            .read_private_to_string(PROPOSAL)
            .is_ok_and(|gambit| gambit.contains("author = \"agent\"")))
    })?;
    let _close = screen.close()?;
    let exit = app.wait(WAIT)?;
    ensure!(exit.success(), "Rat did not close normally: {exit:?}");
    app.terminate()?;

    let restart = bed.launch(AppCommand::new(binary).witness("probes/restart.jsonl"))?;
    let _screen = bed.x11_session(&restart, WindowQuery::title_exact(PRODUCT_NAME), BOOT)?;
    let mut probe: Probe<Observation> = restart.witness()?.typed();
    probe.wait(&restart, WAIT, "restored Sight and Gambits", |frame| {
        frame.state.revision == Some(2)
            && frame.state.open.as_deref() == Some(SHEET)
            && frame.state.selected.as_deref() == Some(NODE)
            && frame.state.gambits == 1
            && frame.state.marks == 1
            && frame.state.fault.is_none()
    })?;
    restart.terminate()?;
    Ok(())
}

fn click(
    probe: &mut Probe<Observation>,
    app: &Application<'_>,
    screen: &X11Session<'_, '_>,
    target: &str,
) -> Result<()> {
    let (x, y) = center(probe, app, target)?;
    let _click = screen.click(x, y, Button::Primary)?;
    Ok(())
}

fn center(
    probe: &mut Probe<Observation>,
    app: &Application<'_>,
    target: &str,
) -> Result<(i16, i16)> {
    let frame = probe.wait_stable(app, WAIT, Duration::from_millis(150), target, |frame| {
        frame.anchor(target).map(|anchor| anchor.rect)
    })?;
    Ok(frame
        .anchor(target)
        .context("stable target absent")?
        .center())
}

fn tool(bed: &Testbed, binary: &Path, name: &str, arguments: &Value) -> Result<Value> {
    let client = bed.launch(
        AppCommand::new(current_exe()?)
            .borrow_read_only(binary)
            .arg("--rpc")
            .arg(binary)
            .arg(name)
            .arg(arguments.to_string()),
    )?;
    let exit = client.wait(WAIT)?;
    ensure!(exit.success(), "{name}: {exit:?}");
    let reply = fs::read_to_string(client.stdout_path())?;
    client.terminate()?;
    serde_json::from_str(reply.trim()).with_context(|| format!("{name}: {reply}"))
}

struct Shell(Child);

impl Drop for Shell {
    fn drop(&mut self) {
        let _signal = self.0.kill();
        let _exit = self.0.wait();
    }
}

fn rpc(binary: &Path, name: &str, mut arguments: Value) -> Result<()> {
    let mut server = Shell(
        Command::new(binary)
            .args(["mcp", "serve"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?,
    );
    let mut input = server.0.stdin.take().context("MCP stdin")?;
    let mut output = BufReader::new(server.0.stdout.take().context("MCP stdout")?);
    writeln!(
        input,
        "{}",
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "rat-acceptance", "version": "1"}
        }})
    )?;
    let hello = reply(&mut output, 1)?;
    ensure!(
        hello["serverInfo"]["name"] == rat_contract::MCP_SERVER,
        "bad initialization: {hello}"
    );
    writeln!(
        input,
        "{}",
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )?;
    arguments["render"] = "json".into();
    writeln!(
        input,
        "{}",
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": name, "arguments": arguments}})
    )?;
    let result = reply(&mut output, 2)?;
    ensure!(
        result["isError"].as_bool() != Some(true),
        "tool refused: {result}"
    );
    let data = result
        .get("structuredContent")
        .context("MCP omitted structured content")?;
    println!("{data}");
    Ok(())
}

fn reply(output: &mut impl std::io::BufRead, id: u32) -> Result<Value> {
    loop {
        let mut line = String::new();
        ensure!(
            output.read_line(&mut line)? != 0,
            "MCP closed before reply {id}"
        );
        let reply: Value = serde_json::from_str(&line)?;
        if reply["id"] == id {
            return reply
                .get("result")
                .cloned()
                .with_context(|| format!("MCP fault: {reply}"));
        }
    }
}

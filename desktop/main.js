"use strict";
// The window around the app. All the work happens in the engine (surface_solar_load_statistics.app, frozen into
// one folder): this file starts it, shows its page and stops it again.
const { app, BrowserWindow, Menu, dialog, session, shell } = require("electron");
const { spawn } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const NAME = "Surface Solar Load", HOME = "https://github.com/Kwabratseur/Surface_Solar_Load_Statistics", WAIT_MS = 90000;      // the first start can be slow (virus scanner)
let engine = null, origin = null, win = null, quitting = false;
const said = [];                             // the last lines of the engine, for when it cannot start
const smoke = app.commandLine.hasSwitch("smoke");

function startEngine() {
  const data = path.join(app.getPath("userData"), "data"), root = path.join(__dirname, ".."), env = { ...process.env };
  const program = app.isPackaged ? path.join(process.resourcesPath, "engine", process.platform === "win32" ? "solar-load.exe" : "solar-load") : process.env.PYTHON || "python3";
  if (!app.isPackaged) env.PYTHONPATH = path.join(root, "src");
  return new Promise((resolve, reject) => {
    engine = spawn(program, [...(app.isPackaged ? [] : ["-m", "surface_solar_load_statistics.app"]), "--no-browser", "--with-parent", "--data", data],
      { cwd: app.isPackaged ? app.getPath("userData") : root, env, stdio: ["pipe", "pipe", "pipe"], windowsHide: true });
    const fail = why => reject(new Error([...said, why].join("\n"))), timer = setTimeout(() => fail("no answer from the engine"), WAIT_MS);
    for (const stream of [engine.stdout, engine.stderr]) {
      let rest = ""; stream.setEncoding("utf8");
      stream.on("data", text => {
        const lines = (rest + text).split(/\r?\n/); rest = lines.pop();
        for (const line of lines) {
          said.push(line); said.splice(0, said.length - 30);
          if (line.startsWith("[app] ")) { clearTimeout(timer); resolve(JSON.parse(line.slice(6)).url); }
        }
      });
    }
    engine.stdin.on("error", () => {});
    engine.on("error", error => { clearTimeout(timer); fail(error.message); });
    engine.on("exit", code => {
      clearTimeout(timer); fail(`the engine stopped (${code})`); engine = null;
      if (origin && !quitting) { dialog.showErrorBox(NAME, "The engine stopped unexpectedly. Start the app again.\n\n" + said.slice(-8).join("\n")); quit(); }
    });
  });
}

function stopEngine() {                      // closing its input asks the engine to stop
  const child = engine; if (!child) return Promise.resolve();
  return new Promise(resolve => {
    const timer = setTimeout(() => { child.kill("SIGKILL"); resolve(); }, 8000);
    child.once("exit", () => { clearTimeout(timer); resolve(); }); child.stdin.end();
  });
}
async function quit() {
  if (quitting) return; quitting = true;
  if (win && !win.isDestroyed()) {
    try { fs.writeFileSync(placeFile(), JSON.stringify({ ...win.getNormalBounds(), maximized: win.isMaximized() })); } catch { /* not worth a message */ }
    win.hide();
  }
  await stopEngine(); app.exit(process.exitCode || 0);
}
const placeFile = () => path.join(app.getPath("userData"), "window.json");
function place() { try { const p = JSON.parse(fs.readFileSync(placeFile(), "utf8")); if (p.width >= 600 && p.height >= 400) return p; } catch { /* the first time */ } return { width: 1440, height: 920 }; }

function menu() {
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    ...(process.platform === "darwin" ? [{ role: "appMenu" }, { role: "editMenu" }] : [{ label: "File", submenu: [{ role: "quit" }] }]),
    { label: "View", submenu: [{ role: "reload" }, { type: "separator" }, { role: "resetZoom" }, { role: "zoomIn" }, { role: "zoomOut" }, { role: "togglefullscreen" }, { type: "separator" }, { role: "toggleDevTools" }] },
    { label: "Help", submenu: [{ label: "Open the data folder", click: () => shell.openPath(path.join(app.getPath("userData"), "data")) }, { label: "Project on GitHub", click: () => shell.openExternal(HOME) }] },
  ]));
}

async function open() {
  const at = place();
  win = new BrowserWindow({ ...at, minWidth: 420, minHeight: 480, title: NAME, backgroundColor: "#eaf0f4", autoHideMenuBar: true, icon: path.join(__dirname, "icon.png"),
    webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false, spellcheck: false } });
  if (at.maximized) win.maximize();
  win.on("close", event => { event.preventDefault(); quit(); });
  // the window only ever shows the engine's own page; a link to somewhere else opens in the browser
  const outside = url => { if (/^https:\/\//.test(url)) shell.openExternal(url); };
  win.webContents.setWindowOpenHandler(({ url }) => { outside(url); return { action: "deny" }; });
  win.webContents.on("will-navigate", (event, url) => { if (!origin || new URL(url).origin !== origin) { event.preventDefault(); outside(url); } });
  await win.loadFile(path.join(__dirname, "loading.html"));
  try {
    const url = await startEngine(); origin = new URL(url).origin;
    if (!win.isDestroyed()) await win.loadURL(url);
    if (smoke) await require("./smoke.js")(win, app.commandLine.getSwitchValue("smoke"), quit);
  } catch (error) {
    if (smoke) { console.error(error.message); process.exitCode = 1; return quit(); }
    if (!quitting && !win.isDestroyed()) await win.loadFile(path.join(__dirname, "loading.html"), { query: { error: error.message.slice(-3000) } });
  }
}

app.commandLine.appendSwitch("disable-component-update");
if (smoke) app.setPath("userData", fs.mkdtempSync(path.join(app.getPath("temp"), "solar-load-")));      // never somebody's own house
if (!app.requestSingleInstanceLock()) app.quit();
else {
  app.on("second-instance", () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });
  app.whenReady().then(() => {
    session.defaultSession.setSpellCheckerEnabled(false);
    session.defaultSession.setPermissionRequestHandler((contents, permission, answer) => answer(["clipboard-sanitized-write", "fullscreen"].includes(permission)));
    menu(); return open();
  });
  app.on("before-quit", event => { event.preventDefault(); quit(); });
}

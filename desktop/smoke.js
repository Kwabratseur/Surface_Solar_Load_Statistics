"use strict";
// surface-solar-load --smoke=picture.png: does the installed app really work here? It takes a place that comes with
// the app, draws the house, adds a window, calculates and downloads the table, saves a picture and stops. CI runs this.
const fs = require("node:fs");

module.exports = async (win, picture, quit) => {
  picture = picture || "smoke.png"; const log = picture.replace(/(\.png)?$/, ".log"); fs.writeFileSync(log, "");
  const say = text => { console.log("[smoke] " + text); fs.appendFileSync(log, "[smoke] " + text + "\n"); };       // a Windows app has no console
  const ask = code => win.webContents.executeJavaScript(`(async () => { try { return await (${code}); } catch (e) { return "error: " + e.message; } })()`);
  const until = async (what, code, seconds) => {
    let last; for (const end = Date.now() + seconds * 1000; Date.now() < end; await new Promise(r => setTimeout(r, 300))) if ((last = await ask(code)) === true) { say(what); return; }
    throw new Error(`not in time: ${what} (${JSON.stringify(last)}); ${JSON.stringify(await ask("APP.S.error"))}`);
  };
  try {
    await until("the page is ready", "!!window.APP && APP.S.places.length >= 2", 60);
    await ask(`document.querySelector("[data-known]").click()`);
    await until("a cloud pattern is shown", `!!APP.S.weather && document.querySelectorAll("#page svg").length >= 2`, 30);
    await ask("APP.go(2)");
    await until("the house stands there with its loads", `!!APP.view.scene && Object.keys(APP.view.texts).length === 6`, 30);
    await new Promise(r => setTimeout(r, 1500));
    const image = await win.webContents.capturePage(), bits = image.toBitmap(), colours = new Set(); fs.writeFileSync(picture, image.toPNG());
    for (let i = 0; i + 3 < bits.length; i += 4 * 97) colours.add(bits.readUInt32LE(i));
    say(`picture ${image.getSize().width} x ${image.getSize().height}, ${colours.size} colours`); if (colours.size < 200) throw new Error("the picture is (almost) empty");
    await ask("APP.go(3)"); await ask(`document.querySelector("#run").click()`);
    await until("twenty years are calculated", `APP.S.result?.surfaces.length === 6 && document.querySelectorAll("#page svg").length === 3`, 90);
    await ask("APP.go(4)");
    await until("the program is written", `document.querySelector("#code")?.textContent.includes("SolarLoads")`, 20);
    await until("the table downloads", `fetch(document.querySelectorAll("a[download]")[1].href).then(r => r.text()).then(t => t.split("\\n").length - 2 === APP.S.result.rows)`, 60);
  } catch (error) { say("FAILED " + error.message); process.exitCode = 1; try { fs.writeFileSync(picture.replace(/(\.png)?$/, "-failed.png"), (await win.webContents.capturePage()).toPNG()); } catch { /* the message says enough */ } }
  await quit();
};

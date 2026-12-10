// Floating pet window. Start the backend first:  python -m backend.main
// then here:  npm install  (once)  and  npm start
const { app, BrowserWindow, screen } = require("electron");

const URL = process.env.CHI_CHI_URL || "http://127.0.0.1:8000/?compact=1";

function createWindow() {
  const { width, height } = screen.getPrimaryDisplay().workAreaSize;
  const win = new BrowserWindow({
    width: 340, height: 520, x: width - 360, y: height - 540,
    alwaysOnTop: true,          // stays above Zoom / Teams
    frame: false, resizable: true, skipTaskbar: false,
    title: "Chi-Chi",
    webPreferences: { contextIsolation: true, nodeIntegration: false },
  });
  win.setAlwaysOnTop(true, "floating");
  const load = () => win.loadURL(URL).catch(() => setTimeout(load, 1500)); // wait for the backend
  load();
}

app.whenReady().then(createWindow);
app.on("window-all-closed", () => app.quit());

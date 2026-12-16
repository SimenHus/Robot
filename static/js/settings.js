import { loadSettings, storageKey } from "./settingService.js";

const ids = {
  sensitivity: "sensitivity",
  deadzone: "deadzone",
  controlMode: "control-mode",
  sendRate: "send-rate"
};

const elements = Object.fromEntries(
  Object.entries(ids).map(([key, id]) =>
    [key, document.getElementById(id)]
  )
);

const message = document.getElementById("settings-message");

function readSettings() {
  return Object.fromEntries(
    Object.entries(elements).map(([key, el]) =>
      [key, el.value]
    )
  );
}

function applySettings(settings) {
  for (const [key, el] of Object.entries(elements)) {
    if (settings[key] !== undefined) {
      el.value = settings[key];
    }
  }

  document.getElementById("sensitivity-value").textContent =
    `${elements.sensitivity.value}%`;
}



elements.sensitivity.addEventListener("input", () => {
  document.getElementById("sensitivity-value").textContent =
    `${elements.sensitivity.value}%`;
});

document.getElementById("save-settings")
  .addEventListener("click", () => {
    localStorage.setItem(storageKey,
      JSON.stringify(readSettings()));
    message.textContent = "Settings saved in this browser.";
});

document.getElementById("reset-settings")
  .addEventListener("click", () => {
    applySettings(defaults);
    message.textContent = "Defaults restored. Save to keep them.";
});

let loaded = loadSettings();
applySettings(loaded);

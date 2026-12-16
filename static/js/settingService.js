
const defaults = {
  sensitivity: 100,
  deadzone: "0.08",
  controlMode: "both",
  sendRate: "20"
};

export const storageKey = "joystick-settings";

export function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    return { ...defaults, ...(saved || {}) };
  } catch {
    return defaults;
  }
}

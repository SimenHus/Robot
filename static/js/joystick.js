import "./websocket.js";
import { loadSettings } from "./settingService.js";

const joystick = document.getElementById("joystick");
const stick = document.getElementById("stick");
const status = document.getElementById("connection-status");
const display = document.getElementById("input-display");
const recenter = document.getElementById("recenter");

const STICK_RANGE = 0.32; // fraction of joystick diameter

const SETTINGS = loadSettings();

let pointerId = null;
let stickX = 0;
let stickY = 0;

const keys = new Set();
const buttons = { a: false, b: false, x: false, y: false };
const keyMap = {
  ArrowUp: "up",    w: "up",
  ArrowDown: "down", s: "down",
  ArrowLeft: "left", a: "left",
  ArrowRight: "right", d: "right",
  " ": "a", Shift: "b",
  e: "x", q: "y"
};

const heldActions = new Map();

function clearInputs() {
  keys.clear();
  Object.keys(buttons).forEach(k => buttons[k] = false);
  heldActions.clear();
  stickX = 0;
  stickY = 0;
  pointerId = null;

  document.querySelectorAll(".action.pressed")
    .forEach(el => el.classList.remove("pressed"));

  updateStickVisual();
}

function getState() {
  let x = stickX;
  let y = stickY;

  if (keys.has("left")) x -= 1;
  if (keys.has("right")) x += 1;
  if (keys.has("up")) y -= 1;
  if (keys.has("down")) y += 1;

  // Normalize diagonal movement.
  const length = Math.hypot(x, y);
  if (length > 1) {
    x /= length;
    y /= length;
  }

  if (Math.abs(x) < SETTINGS["deadzone"]) x = 0;
  if (Math.abs(y) < SETTINGS["deadzone"]) y = 0;

  return {
    timestamp: Math.floor(Date.now() / 1000),
    name: "web",
    axes: [Number(x.toFixed(3)), Number(y.toFixed(3))], // Convert axes to list of axes
    buttons: Object.values(buttons) // Convert buttons to list of values
  };
}

function updateDisplay(state) {
  if (state.axes[0] === 0 && state.axes[1] === 0 &&
      !Object.values(state.buttons).some(Boolean)) {
    display.textContent = "Neutral";
    return;
  }

  display.textContent =
    `X: ${state.axes[0].toFixed(2)} · Y: ${state.axes[1].toFixed(2)}`;
}

function sendInput() {
  const state = getState();
  updateDisplay(state);

  window.connection.send("control.input", state);
}

// Keyboard input.
window.addEventListener("keydown", event => {
  const key = event.key.length === 1
    ? event.key.toLowerCase()
    : event.key;

  const action = keyMap[key];
  if (!action) return;

  event.preventDefault();

  if (["up", "down", "left", "right"].includes(action)) {
    keys.add(action);
  } else {
    buttons[action] = true;
  }
});

window.addEventListener("keyup", event => {
  const key = event.key.length === 1
    ? event.key.toLowerCase()
    : event.key;

  const action = keyMap[key];
  if (!action) return;

  if (["up", "down", "left", "right"].includes(action)) {
    keys.delete(action);
  } else {
    buttons[action] = false;
  }
});

// Avoid stuck keys when the browser loses focus.
window.addEventListener("blur", clearInputs);

document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearInputs();
});

// Virtual joystick using Pointer Events.
function updateJoystick(event) {
  const rect = joystick.getBoundingClientRect();
  const cx = rect.left + rect.width / 2;
  const cy = rect.top + rect.height / 2;

  let dx = (event.clientX - cx) / (rect.width * STICK_RANGE);
  let dy = (event.clientY - cy) / (rect.height * STICK_RANGE);

  const length = Math.hypot(dx, dy);
  if (length > 1) {
    dx /= length;
    dy /= length;
  }

  stickX = dx;
  stickY = dy;
  updateStickVisual();
}

function updateStickVisual() {
  stick.style.left = `${50 + stickX * 32}%`;
  stick.style.top = `${50 + stickY * 32}%`;
}

joystick.addEventListener("pointerdown", event => {
  if (pointerId !== null) return;

  pointerId = event.pointerId;
  joystick.setPointerCapture(pointerId);
  updateJoystick(event);
});

joystick.addEventListener("pointermove", event => {
  if (event.pointerId === pointerId) {
    updateJoystick(event);
  }
});

function releaseJoystick(event) {
  if (event.pointerId !== pointerId) return;

  pointerId = null;
  stickX = 0;
  stickY = 0;
  updateStickVisual();
}

joystick.addEventListener("pointerup", releaseJoystick);
joystick.addEventListener("pointercancel", releaseJoystick);
joystick.addEventListener("lostpointercapture", () => {
  pointerId = null;
  stickX = 0;
  stickY = 0;
  updateStickVisual();
});

// Hold-to-activate action buttons.
document.querySelectorAll(".action").forEach(button => {
  const action = button.dataset.action;

  button.addEventListener("pointerdown", event => {
    event.preventDefault();

    if (heldActions.has(event.pointerId)) return;
    heldActions.set(event.pointerId, action);
    buttons[action] = true;
    button.classList.add("pressed");

    try {
      button.setPointerCapture(event.pointerId);
    } catch (_) {}
  });

  function releaseButton(event) {
    if (!heldActions.has(event.pointerId)) return;

    const heldAction = heldActions.get(event.pointerId);
    heldActions.delete(event.pointerId);

    // Another finger may still be holding this same button.
    buttons[heldAction] = [...heldActions.values()]
      .includes(heldAction);

    button.classList.toggle("pressed", buttons[action]);
  }

  button.addEventListener("pointerup", releaseButton);
  button.addEventListener("pointercancel", releaseButton);
  button.addEventListener("lostpointercapture", releaseButton);
});

recenter.addEventListener("click", clearInputs);

// Poll at a fixed rate, independently of browser rendering.
setInterval(sendInput, SETTINGS["send-rate"]);

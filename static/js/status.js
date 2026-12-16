
(() => {
  const el = id => document.getElementById(id);

  // DEMO ONLY: replace this timer with backend telemetry.
  let uptimeSeconds = 0;

  function formatUptime(seconds) {
    const days = Math.floor(seconds / 86400);
    const hours = Math.floor((seconds % 86400) / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    const secs = seconds % 60;

    return `${days}d ${hours}h ${minutes}m ${secs}s`;
  }

  function renderStatus(data) {
    el("ws-status").textContent =
      data.connected ? "Connected" : "Disconnected";

    el("system-state").textContent =
      data.connected ? "Online" : "Offline";

    el("system-state").className =
      `state-badge ${data.connected ? "online" : "warning"}`;

    el("uptime").textContent = formatUptime(data.uptimeSeconds);
    el("cpu-temp").textContent = `${data.cpuTemp.toFixed(1)} °C`;
    el("memory").textContent = `${data.memoryPercent}%`;

    el("memory-bar").style.width =
      `${Math.max(0, Math.min(100, data.memoryPercent))}%`;

    el("control-mode").textContent = data.controlMode;
    el("last-input").textContent = data.lastInput;
    el("last-update").textContent = new Date().toLocaleTimeString();
  }

  function demoUpdate() {
    uptimeSeconds++;

    renderStatus({
      connected: true,
      uptimeSeconds,
      cpuTemp: 45 + Math.random() * 4,
      memoryPercent: 35 + Math.floor(Math.random() * 5),
      controlMode: "Keyboard + touch",
      lastInput: "Neutral"
    });
  }

  demoUpdate();
  setInterval(demoUpdate, 1000);
})();

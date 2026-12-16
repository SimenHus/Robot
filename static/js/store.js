import { renderNavigation } from "./ui/navigation.js";
import { renderMap } from "./ui/map.js";
import { renderStatus } from "./ui/status.js";
import { renderRaw } from "./ui/raw.js";
import { renderAttitude } from "./ui/attitude.js";
import { renderMotion } from "./ui/motion.js";


const state = {

    latitude: null,
    longitude: null,
    heading: null,
    altitude: null,
    timestamp: null,
    lastRawEvent: null,

    roll: null,
    pitch: null,
    heave: null,
    ax: null,
    ay: null,
    az: null,

    statuses: {}
};

function statusMessage(event) {
    for (const status of event.statuses) {
        state.statuses[status.source] = status;
    }
}

export function updateState(event) {
    state.lastRawEvent = event;

    // state.latitude = event.latitude;
    // state.longitude = event.longitude;
    // state.altitude = event.altitude;
    // state.heading = event.heading;
    // state.timestamp = event.timestamp;
    
    state.roll = event.roll;
    state.pitch = event.pitch;
    state.heave = event.heave;
    // state.ax = event.ax;
    // state.ay = event.ay;
    // state.az = event.az;
    
    renderAll();
}


export function renderAll() {
    renderNavigation(state);
    renderMap(state);
    renderStatus(state);
    renderRaw(state);
    renderAttitude(state);
    renderMotion(state);
}

export function renderNavigation(state) {

    if (state.latitude) {
        document.getElementById("latitude").textContent =
            state.latitude.toFixed(6);
    }

    if (state.longitude) {
        document.getElementById("longitude").textContent =
            state.longitude.toFixed(6);
    }

    if (state.altitude) {
        document.getElementById("altitude").textContent =
            `${state.altitude.toFixed(1)} m`;
    }

    if (state.heading) {

        document.getElementById("heading").textContent =
            `${state.heading.toFixed(1)}°`;
    }

    if (state.timestamp) {

        document.getElementById("utcTime").textContent =
            new Date(state.timestamp * 1000).toUTCString();
    }

}
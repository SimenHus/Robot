export function renderMotion(state) {

    if (state.heave != null) {

        document.getElementById("heave").textContent =
            `${state.heave.toFixed(2)} m`;


        const indicator =
            document.getElementById("heave-indicator");


        const value =
            Math.max(
                -1,
                Math.min(1, state.heave)
            );


        indicator.style.transform =
            `translate(-50%, calc(-50% - ${value * 50}px))`;
    }


    if (state.ax != null) {

        document.getElementById("acceleration-x").textContent =
            `${state.ax.toFixed(2)} m/s²`;
    }


    if (state.ay != null) {

        document.getElementById("acceleration-y").textContent =
            `${state.ay.toFixed(2)} m/s²`;
    }


    if (state.az != null) {

        document.getElementById("acceleration-z").textContent =
            `${state.az.toFixed(2)} m/s²`;
    }
}
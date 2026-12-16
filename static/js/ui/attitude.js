export function renderAttitude(state) {

    if (state.roll == null || state.pitch == null) {
        return;
    }

    document.getElementById("roll").textContent =
        `${state.roll.toFixed(1)}°`;

    document.getElementById("pitch").textContent =
        `${state.pitch.toFixed(1)}°`;


    if (state.heading != null) {

        document.getElementById("heading").textContent =
            `${state.heading.toFixed(1)}°`;

    }


    const horizon =
        document.getElementById("horizon");

    horizon.style.transform =
        `translateY(${state.pitch * 3}px) rotate(${-state.roll}deg)`;
}
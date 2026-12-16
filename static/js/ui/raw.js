export function renderRaw(state) {

    if (!state.lastRawEvent)
        return;

    document.getElementById("raw-event").textContent =
        JSON.stringify(
            state.lastRawEvent,
            null,
            2
        );

}

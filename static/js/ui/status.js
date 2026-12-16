const SENSOR_ELEMENTS = {

    navigation: {
        light: "navigation-status-light",
        panelLight: "navigation-panel-status-light",
        text: "navigation-status-text"
    },

    imu: {
        light: "imu-status-light",
        panelLight: "imu-panel-status-light",
        text: "imu-status-text"
    },

    timesync: {
        light: "timesync-status-light"
    }
};


export function renderStatus(state) {

    for (
        const [source, elements]
        of Object.entries(SENSOR_ELEMENTS)
    ) {

        renderSensor(
            state.statuses[source],
            elements
        );
    }
}


function renderSensor(status, elements) {

    const level =
        status?.level ?? "error";


    updateLight(
        elements.light,
        level
    );


    if (elements.panelLight) {

        updateLight(
            elements.panelLight,
            level
        );
    }


    if (elements.text) {

        const text =
            status
                ? `${status.message} · ${formatAge(status.age)}`
                : "No data";

        document.getElementById(
            elements.text
        ).textContent = text;
    }
}


function updateLight(id, level) {

    const element =
        document.getElementById(id);

    if (!element) {
        return;
    }


    element.classList.remove(
        "green",
        "yellow",
        "red"
    );


    switch (level) {

        case "ok":
            element.classList.add("green");
            break;

        case "warning":
            element.classList.add("yellow");
            break;

        case "error":
        default:
            element.classList.add("red");
            break;
    }
}


function formatAge(age) {

    if (age == null) {
        return "--";
    }

    if (age < 1) {
        return `${(age * 1000).toFixed(0)} ms`;
    }

    return `${age.toFixed(1)} s`;
}
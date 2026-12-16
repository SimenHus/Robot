
import "./websocket.js";
import { updateState } from "./store.js";
import { renderAll } from "./store.js";


window.connection.on("sensor.readings", message => {
    updateState(message.data);
});

setInterval(renderAll, 100);
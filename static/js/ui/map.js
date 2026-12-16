
// Create map
const map = L.map("map").setView(
    [63.4305, 10.3951],   // initial position (Trondheim example)
    12
);


// OpenStreetMap layer
L.tileLayer(
    "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    {
        maxZoom: 19,
        attribution:
          '&copy; OpenStreetMap contributors'
    }
).addTo(map);


// Current position marker
let marker = null;


// Track line
let track = L.polyline(
    [],
    {
        smoothFactor: 1
    }
).addTo(map);




export function renderMap(state) {

    if (!state.latitude)
        return;

    const position = [
        state.latitude,
        state.longitude
    ];

    if (!marker) {

        marker = L.marker(position).addTo(map);

        map.setView(position, 15);

    }
    else {

        marker.setLatLng(position);

    }

    track.addLatLng(position);

}

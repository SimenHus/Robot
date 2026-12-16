export function utcSecondsSinceMidnight() {

    const now = new Date();

    return (
        now.getUTCHours() * 3600 +
        now.getUTCMinutes() * 60 +
        now.getUTCSeconds() +
        now.getUTCMilliseconds() / 1000
    );
}


export function utcSecondsAge(utcSeconds) {
    return Date.now() / 1000 - utcSeconds;
}
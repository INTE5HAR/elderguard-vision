"""Every sentence a person hears or reads, in one place."""

from __future__ import annotations

ARE_YOU_OKAY = "Are you okay? Do you need help? If you are fine, stand up, or press I'm okay."
# There is no microphone, so never suggest that a spoken answer was heard or missed. Nothing
# about help coming either: a message that was sent may not have been read. The person may have
# just stood up, so "you have not got up" could be wrong too.
STILL_UNSURE = "I cannot tell if you are safe. Are you okay? If you are, press I'm okay."
BACK_UP = "Good, you are back up."
BACK_UP_BUT_OPEN = "You look okay again. This stays open until someone confirms you are safe."

CAUSES = {
    "fall": "fall, then still on the floor",
    "fall_hidden": "fall, then out of sight",
    "long_lie": "lying on the floor for a long time",
}
_CAUSE_TEXT = {
    "fall": "A fall was detected and the person stayed on the floor.",
    "fall_hidden": "A fall was detected and the person has not been seen getting up.",
    "long_lie": "Someone has been lying on the floor for a while. No fall was seen.",
}
_CLOSE_TEXT = {
    "false_alarm": "marked this as a false alarm",
    "im_okay": "pressed “I'm okay”",
    "resolved": "closed the incident",
}


def duration(seconds: float) -> str:
    if seconds < 90:
        return f"{round(seconds)} seconds"
    if seconds < 90 * 60:
        return f"{round(seconds / 60)} minutes"
    return f"{round(seconds / 3600)} hours"


def tier(n: int, cause: str, elapsed: float, upright: bool) -> str:
    head = {
        1: "⚠️ Possible fall at home",
        2: "⚠️ Possible fall at home. Nobody has responded yet",
        3: "🚨 URGENT: nobody has responded to a possible fall",
    }[n]
    lines = [head, "", _CAUSE_TEXT[cause], f"This started {duration(elapsed)} ago."]
    if upright:
        lines.append(
            "The camera now sees the person upright, but nobody has confirmed they are safe."
        )
    if n == 3:
        lines.append("If you cannot reach them right now, call your local emergency services.")
    else:
        lines.append("Please call or check on them, then press a button below.")
    return "\n".join(lines)


def upright() -> str:
    return (
        "The camera now sees the person upright.\n"
        "The incident stays open until one of you confirms they are safe."
    )


def down_again() -> str:
    return "⚠️ The person is on the floor again. Please check on them now."


def on_it(who: str, seconds: float) -> str:
    return (
        f"{who} is on it. Alerts are paused for {duration(seconds)}.\n"
        "Press “Close incident” once the person is safe."
    )


def resumed(who: str | None) -> str:
    return (
        f"⚠️ {who or 'Someone'} said “On it”, but the incident is still open.\n"
        "Alerts have started again. Is the person safe?"
    )


def closed(reason: str, who: str) -> str:
    return f"✅ Incident closed. {who} {_CLOSE_TEXT.get(reason, 'closed the incident')}."


def feed_lost(seconds: float) -> str:
    return (
        f"📷 The camera has sent no picture for {duration(seconds)}.\n"
        "Falls cannot be detected until it is back."
    )


def feed_back() -> str:
    return "📷 The camera is working again."

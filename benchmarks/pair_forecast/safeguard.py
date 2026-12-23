"""The status of a "no detected harm" rule."""


def safeguard(passed, changed):
    """A rule that no changed prediction exercised has not been tested."""
    if changed < 0:
        raise ValueError("The number of changed predictions cannot be negative")
    if not changed:
        return "not tested"
    return "passed" if passed else "failed"


def report_weather(checks, weather_panel):
    """Print the status. Report files keep their published boolean checks."""
    changed = weather_panel["cold"].get("changed", 0)
    status = safeguard(checks["weather"], changed)
    print(f"weather safeguard: {status} ({changed} predictions changed)")

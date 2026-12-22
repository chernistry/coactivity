"""Static, bounded SVG views over a validated evidence snapshot."""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
from html import escape
import math

from coactivity.provenance import stable_id
from coactivity.schema import TimeKind, json_value

_MAX_NODES, _MAX_EDGES, _MAX_EVENTS = 32, 200, 200

HEADER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Coactivity evidence</title>
<style>
*{box-sizing:border-box}
body{max-width:72rem;margin:3vw auto;padding:0 1.2rem;font:1rem/1.5 system-ui;color:#173548}
.finding{border-left:.28rem solid #14736e;padding:.85rem 1.1rem;background:#eef7f6;margin:1rem 0;overflow-wrap:anywhere}
.finding p:last-child{margin:0}
.finding strong{color:#154c51}
h1,h2,h3,p,figure{margin:0 0 .6rem}h1{font-size:clamp(1.8rem,5vw,2.8rem);letter-spacing:-.04em}
h2{margin-top:1.6rem;font-size:1.22rem}h3{font-size:1rem}
header{border-bottom:2px solid #143a50;padding-bottom:.7rem}
figure{min-width:0}figcaption,.note{font-size:.88rem;color:#4c6373;overflow-wrap:anywhere}
.views{display:grid;grid-template-columns:2fr 3fr;gap:2rem}
svg{display:block;width:100%;background:#f4f8f9;margin:.6rem auto}
ol{padding-left:1.5rem;columns:2;overflow-wrap:anywhere}
details{border-top:1px solid #b6c9d2;padding:.9rem 0}summary{cursor:pointer;color:#065c69;font-weight:600}
summary:focus-visible{outline:2px solid #b9601f}details[open]>summary{margin-bottom:.65rem}
pre,summary,td{overflow-wrap:anywhere;white-space:pre-wrap}
.scroll{overflow-x:auto}table{width:100%;min-width:44rem;table-layout:fixed;border-collapse:collapse}
td,th{text-align:left;vertical-align:top;border-bottom:1px solid #deeaef;padding:.45rem;font-size:.85rem}
th{background:#f4f8f9;color:#37566c}pre{padding:1rem;background:#f1f6f8}details details{margin-top:1rem}
@media(max-width:48rem){.views{display:block}}
</style></head><body><header><h1>Coactivity evidence</h1>"""


def _label(value):
    return escape(value if len(value) <= 16 else value[:15] + "…")


def _network(actors, edges):
    if not actors:
        return "<p>No actors in this snapshot.</p>"
    if len(actors) > _MAX_NODES or len(edges) > _MAX_EDGES:
        return (
            f"<p>Graph summarized for {len(actors)} actors and {len(edges)} results. "
            f"Drawing limit is {_MAX_NODES} actors and {_MAX_EDGES} results. "
            "All edge records remain below.</p>"
        )

    # Position by sorted label only. Distance carries no statistical meaning.
    positions = {}
    height = 140 if len(actors) <= 2 else 300
    for i, actor in enumerate(actors):
        if len(actors) <= 2:
            positions[actor] = (210 if len(actors) == 1 else 90 + 240 * i, 68)
            continue
        angle = i * math.tau / len(actors) - math.pi / 2
        rx, ry = (122, 100) if len(actors) <= 4 else (160, 118)
        positions[actor] = (
            round(210 + rx * math.cos(angle)),
            round(150 + ry * math.sin(angle)),
        )
    links = Counter(tuple(sorted((e.source, e.target))) for e in edges)
    parts = [
        '<svg id="network" role="img" aria-label="Inferred actor associations" '
        f'viewBox="0 0 420 {height}" font-family="sans-serif">'
    ]
    radius = 10 if len(actors) > 16 else 16
    for (a, b), count in sorted(links.items()):
        x, y = positions[a]
        u, v = positions[b]
        path = f"M{x} {y} L{u} {v}" if a != b else f"M{x} {y} c-35 -35 35 -35 0 0"
        parts.append(
            f'<path d="{path}" fill="none" stroke="#438d92" stroke-width="{min(6, count + 1)}">'
            f"<title>{_label(a)} · {_label(b)} · {count} result(s)</title></path>"
        )
        if len(actors) == 2 and a != b:
            label = "result" if count == 1 else "results"
            parts.append(
                f'<text x="210" y="55" text-anchor="middle" fill="#065c69" font-size="12">{count} {label}</text>'
            )
    for i, actor in enumerate(actors, 1):
        x, y = positions[actor]
        parts.append(
            f'<circle cx="{x}" cy="{y}" r="{radius}" fill="#173e52"><title>{_label(actor)}</title></circle>'
            f'<text x="{x}" y="{y + 4}" text-anchor="middle" fill="white" font-size="12">{i}</text>'
        )
        if len(actors) <= 4:
            parts.append(
                f'<text x="{x}" y="{y + 29}" text-anchor="middle" fill="#123648" font-size="11">{_label(actor)}</text>'
            )
    parts.append(
        "</svg><figcaption>Lines group inferred results by pair. "
        "Placement reflects label order. Distance has no statistical meaning.</figcaption>"
    )
    if len(actors) > 4 or any(len(actor) > 16 for actor in actors):
        parts.append(
            "<ol>" + "".join(f"<li>{escape(actor)}</li>" for actor in actors) + "</ol>"
        )
    return "".join(parts)


def _timeline(timed):
    if not timed:
        return "<p>No usable occurrence times.</p>"
    if len(timed) > _MAX_EVENTS:
        return (
            f"<p>Timeline summarized for {len(timed)} timed events. Drawing limit is "
            f"{_MAX_EVENTS} events. The chronological table below is complete.</p>"
        )
    actors = sorted({e.actor_id for e in timed})
    y = {actor: 36 + 32 * i for i, actor in enumerate(actors)}
    end = 32 * len(actors) + 25
    start_time, end_time = timed[0].event_time, timed[-1].event_time
    micros = timedelta(microseconds=1)
    span = (end_time - start_time) // micros
    parts = [
        f'<svg id="timeline" role="img" aria-label="Occurrence times by actor in UTC" '
        f'viewBox="0 0 630 {end + 42}" font-family="sans-serif" font-size="13">'
    ]
    for actor in actors:
        parts.append(
            f'<text x="12" y="{y[actor] + 4}" fill="#173e52">{_label(actor)}</text>'
            f'<path d="M155 {y[actor]} H606" stroke="#cadce3"/>'
        )
    for event in timed:
        elapsed = (event.event_time - start_time) // micros
        x = 155 + 451 * elapsed / span if span else 380
        title = (
            f"<title>{_label(event.event_id)} · {json_value(event.event_time)}</title>"
        )
        if event.time_quality.kind == TimeKind.INFERRED:
            parts.append(
                f'<rect x="{x - 5:.2f}" y="{y[event.actor_id] - 5}" width="10" height="10" fill="#b85a16">{title}</rect>'
            )
        else:
            parts.append(
                f'<circle cx="{x:.2f}" cy="{y[event.actor_id]}" r="5" fill="#007b76">{title}</circle>'
            )
    ticks = (
        [(155, "start", start_time), (606, "end", end_time)]
        if span
        else [(380, "middle", start_time)]
    )
    for x, anchor, instant in ticks:
        parts.append(
            f'<text x="{x}" y="{end + 18}" fill="#37566c" text-anchor="{anchor}">{json_value(instant)}</text>'
        )
    parts.append(
        "</svg><figcaption>UTC occurrence times. Circles indicate observed clocks, "
        "squares indicate inferred clocks. Coincident marks can overlap.</figcaption>"
    )
    return "".join(parts)


def event_table(events):
    parts = [
        '<div class="scroll"><table><thead><tr><th>Event</th><th>Actor</th><th>Type</th>'
        "<th>Occurrence (UTC)</th><th>Time quality</th><th>Provenance</th></tr></thead><tbody>"
    ]
    for e in events:
        cells = (
            e.event_id,
            e.actor_id,
            e.event_type,
            json_value(e.event_time) or "Unknown",
            e.time_quality.kind.value,
            e.provenance_id,
        )
        parts.append(
            "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in cells) + "</tr>"
        )
    return "".join(parts) + "</tbody></table></div>"


def _order_note(edges):
    """Interpret a single fair-order result without selecting a winning pair."""
    tests = [edge for edge in edges if edge.result.capability_id == "CAP-ORDER"]
    if len(tests) != 1:
        return ""
    edge, = tests
    result = edge.result
    params = result.null_model.parameters
    first = params.get("first_count")
    n = result.support.episodes
    if result.null_model.id != "independent_fair_order" or type(first) is not int or not 0 <= first <= n:
        return ""
    # A graph consumer can exchange endpoints on an undirected edge.
    # Recover the order statistic's lexical convention and verify its labels.
    actors = sorted((edge.source, edge.target))
    if stable_id("pair", {"namespace": result.namespace, "actors": actors}) != result.candidate_id:
        return ""
    if n < 2 or result.p_value is None:
        return '<aside class="finding">Too few strictly ordered episodes for an order inference.</aside>'
    a, b = map(escape, actors)
    return (
        '<aside class="finding">'
        f"<p><strong>{a} preceded {b} in {first} of {n} untied episodes.</strong></p>"
        f"<p>Under independent, equally likely orders, the two-sided probability of "
        f"consistency at least this high is <strong>p = {result.p_value:.5g}</strong>. "
        "Different response speeds or a shared schedule could also explain the order.</p></aside>"
    )


def overview(edges, events):
    actors = sorted(
        {e.actor_id for e in events}
        | {actor for e in edges for actor in (e.source, e.target)}
    )
    timed = sorted(
        (e for e in events if e.usable_event_time),
        key=lambda e: (e.event_time, e.event_id),
    )
    unknown = sorted(
        (e for e in events if not e.usable_event_time), key=lambda e: e.event_id
    )
    return (
        f"<p>{len(actors)} actors · {len(edges)} edge results · {len(events)} events</p></header>"
        + _order_note(edges)
        + '<section class="views"><figure><h2>Inferred associations</h2>'
        + _network(actors, edges)
        + "</figure><figure><h2>Event timeline</h2>"
        + _timeline(timed)
        + "</figure></section>"
        + f"<details><summary>Chronological events ({len(timed)})</summary>{event_table(timed)}</details>"
        + f"<details><summary>Unknown or unusable occurrence times ({len(unknown)})</summary>{event_table(unknown)}</details>"
        + '<h2>Edge evidence</h2><p class="note">Expand a result to review its cited events and assumptions.</p>'
    )

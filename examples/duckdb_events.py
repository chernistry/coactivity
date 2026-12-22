"""Read a typed event table in memory. Requires pyarrow and duckdb."""

from __future__ import annotations

from coactivity.interchange import events_to_arrow
from coactivity.schema import Event


def counts_by_actor(events, event_type: str):
    """Group within a namespace. The filter is a bound value, never SQL text."""
    import duckdb

    table = events_to_arrow(events)
    with duckdb.connect(
        ":memory:", config={"enable_external_access": "false"}
    ) as connection:
        connection.register("event_rows", table)
        return connection.execute(
            """
            SELECT namespace, actor_id, count(*) AS events
            FROM event_rows WHERE event_type = ?
            GROUP BY namespace, actor_id ORDER BY namespace, actor_id
            """,
            [event_type],
        ).fetchall()


if __name__ == "__main__":
    time = "2025-01-01T12:15:00Z"
    batch = [Event("evt-1", "station-1", time, time, "sample")]
    print(counts_by_actor(batch, "sample"))

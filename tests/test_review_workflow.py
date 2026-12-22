"""Check the exported workflow offline. The JS test needs only a local Node runtime."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from coactivity.review import ReviewRow, sheets_plan


WORKFLOW = Path(__file__).parents[1] / "examples" / "n8n-review.json"


def test_workflow_has_no_live_node_or_credential():
    flow = json.loads(WORKFLOW.read_text(encoding="utf-8"))
    assert flow["active"] is False
    assert [node["type"] for node in flow["nodes"]] == [
        "n8n-nodes-base.manualTrigger",
        "n8n-nodes-base.code",
        "n8n-nodes-base.code",
    ]
    assert all("credentials" not in node for node in flow["nodes"])
    for a, b in zip(flow["nodes"], flow["nodes"][1:]):
        assert flow["connections"][a["name"]]["main"] == [
            [{"node": b["name"], "type": "main", "index": 0}]
        ]
    assert flow["nodes"][-1]["name"] not in flow["connections"]


@pytest.mark.skipif(
    not shutil.which("node"), reason="external Node runtime unavailable"
)
def test_js_matches_raw_projection_and_holds_on_invalid_inputs():
    program = r"""
const vm = require('node:vm');
const flow = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
function run(i, packets) {
    const source = flow.nodes[i].parameters.jsCode;
    const result = vm.runInNewContext('(function(){' + source + '})()', {
        $input: {all: () => packets}
    }, {timeout: 1000, contextCodeGeneration: {strings: false, wasm: false}});
    return JSON.parse(JSON.stringify(result[0].json));
}
const fixture = run(1, []);
const {snapshot, rows} = fixture;
const plan = (snapshot, rows) => run(2, [{json: {snapshot, rows}}]);
const first = plan(snapshot, rows);
const written = snapshot.concat(first.batch.data[0].values.map(r => [...r, 'human']));
const conflict = [...rows[0]];
conflict[1] = '9'.repeat(64);
const bad = [plan([], rows), plan(snapshot, [[]]), plan(snapshot, [...rows, conflict]),
             plan(written, [conflict]), plan(written.concat([written[1]]), rows)];
console.log(JSON.stringify({fixture, first, replay: plan(written, rows),
                            good: plan(snapshot, [rows[0]]), bad}));
"""
    tested = subprocess.run(
        ["node", "-e", program],
        input=WORKFLOW.read_bytes(),
        capture_output=True,
        check=True,
        timeout=10,
    )
    report = json.loads(tested.stdout)
    fixture = report["fixture"]
    rows = [ReviewRow(*cells) for cells in fixture["rows"]]
    assert report["first"] == {
        "approved": False,
        "route": "hold",
        "batch": sheets_plan(rows, fixture["snapshot"]),
    }
    assert report["good"] == {
        "approved": False,
        "route": "review",
        "batch": sheets_plan(rows[:1], fixture["snapshot"]),
    }
    for result in [report["replay"], *report["bad"]]:
        assert result == {"approved": False, "route": "hold", "batch": None}

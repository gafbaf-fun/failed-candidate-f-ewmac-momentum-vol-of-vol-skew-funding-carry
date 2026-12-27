"""Render the frozen Candidate F development report as standalone HTML."""

import argparse
import json
import math
from pathlib import Path

REPORT = Path("reports/candidate_f_dev_v1.json")
POLICIES = (
    "F1_trend_ts_only__slps", "F2_trend_ts_xs__slps", "F3_trend_vov__slps",
    "F4_trend_skew__slps", "F5_tri_alpha__slps", "F6_tri_gvol__slps",
    "F7_tri_gdd__slps", "F8_tri_full_gates__slps", "F9_trend_ts_xs__long_spot",
    "F10_tri_full_gates__long_spot", "F11_tri_vov_dampen__long_spot",
    "F12_quad_funding_carry__slps",
)

HEAD = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Candidate F · Net CAGR versus SPY</title>
<style>
html,body,main{background:transparent;margin:0;padding:0}
body{color:var(--foreground,#202733);font:14px/1.45 var(--font-sans,system-ui,sans-serif);
font-variant-numeric:tabular-nums}
main{max-width:728px;margin:auto}
strong{font-size:18px}
small,p{color:var(--muted-foreground,#546174);font-size:12px}
p{margin:3px 0 12px}
table{width:100%;border-collapse:collapse;table-layout:fixed;font-size:13px}
th:first-child{width:42px;text-align:left}
th,td{padding:6px 0;border-bottom:1px solid var(--border,#d7dce3)}
td{padding-left:clamp(6px,2vw,16px)}
div{display:grid;grid-template-columns:1fr 54px;gap:4px;align-items:center;text-align:right}
i{position:relative;height:16px}
i:before{content:"";position:absolute;left:50%;height:16px;border-left:1px solid var(--border,#a3acb8)}
b{position:absolute;top:3px;height:10px;background:var(--chart-1,#087f78);border-radius:2px}
.loss{background:var(--chart-2,#bf612d)}
</style><body><main>
"""


def cagr(summary, label):
    value = summary.get("cagr") if isinstance(summary, dict) else None
    if type(value) not in (int, float) or not math.isfinite(value * 100.0):
        raise ValueError(f"{label} requires a finite numeric CAGR")
    return value


def cell(delta, scale):
    kind, side = ("loss", "right") if delta < 0 else ("gain", "left")
    width = abs(delta) / scale * 50
    label = f"{delta:+.2f}" if delta else "0.00"
    if 0 < abs(delta) < 0.005:
        label = "+&lt;0.01" if delta > 0 else "−&lt;0.01"
    return (f'<td title="{delta:.12g} pp"><div><i aria-hidden="true">'
            f'<b class="{kind}" style="{side}:50%;width:{width:.6f}%"></b></i>{label}</div></td>')


def render(report):
    verdict = report["evaluation"]["verdict"]
    if verdict not in ("PROMOTE_TO_PROPOSAL", "REJECT_IN_DEVELOPMENT"):
        raise ValueError("Unknown official gate verdict")
    headers, columns = [], []
    for key, years in (("dev1", "2008–2016"), ("dev2", "2020–2023")):
        window = report[key]
        spy = cagr(window["spy_summary"], f"{key} SPY")
        policies = window["policies"]
        if not isinstance(policies, dict) or policies.keys() != set(POLICIES):
            raise ValueError(f"{key} requires the frozen F1–F12 policy set")
        headers.append(f"<th>{years}<br><small>SPY {spy:.2%}</small></th>")
        columns.append([
            (cagr(policies[pid]["summary"], f"{key} {pid}") - spy) * 100
            for pid in POLICIES
        ])

    rows = list(zip(*columns))
    scale = max(abs(d) for row in rows for d in row) or 1
    if not math.isfinite(scale):
        raise ValueError("Nonfinite CAGR difference")
    wins = sum(a > 0 and b > 0 for a, b in rows)
    body = "".join(
        f'<tr><th scope="row" title="{pid}">{pid.split("_")[0]}</th>'
        f'{cell(a, scale)}{cell(b, scale)}</tr>'
        for pid, (a, b) in zip(POLICIES, rows)
    )
    return HEAD + f"""<strong>{wins} of 12 policies beat SPY in both windows</strong>
<p>Official gate verdict · {verdict}</p>
Net CAGR minus SPY in percentage points (pp)
<table><thead><tr><th>Policy</th>{''.join(headers)}</tr></thead>
<tbody>{body}</tbody></table>
<p>Both scales run from −{scale:.2f} to +{scale:.2f} pp. Center marks zero.</p>
</main></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REPORT)
    parser.add_argument("--output", type=Path, default=REPORT.with_name("candidate_f_dev_v1_chart.html"))
    args = parser.parse_args()
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError("Input and output must differ")
        html = render(json.loads(args.input.read_text(encoding="utf-8")))
        args.output.write_text(html, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(f"Cannot render report: {exc}")


if __name__ == "__main__":
    main()

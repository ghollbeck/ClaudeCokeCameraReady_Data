#!/usr/bin/env python3
"""
dashboard_pressure.py -- render a LIVE, self-contained HTML dashboard for the
economic-pressure threshold rerun. Reads results.csv + status.json and emits a
single dashboard.html (plots embedded as base64 PNGs, no external deps, auto-
refresh) that you just open in a browser and watch fill in.

Used by pressure_threshold_runner.py after every cell; also runnable standalone:
    python dashboard_pressure.py <run_dir>
"""
from __future__ import annotations
import base64
import csv
import io
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#1f6f66", "#b6862c", "#b4472f", "#2f77b0", "#7a5cc0", "#3f7d54"]


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _load(csv_path):
    if not os.path.exists(csv_path):
        return []
    with open(csv_path) as f:
        return [r for r in csv.DictReader(f) if r.get("error", "") == ""]


def _curve(rows, value_key):
    """(model,history) -> sorted [(balance, mean(value), n)]."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[(r["model"], r["history_mode"])][float(r["balance"])].append(float(r[value_key]))
    out = {}
    for grp, bymal in acc.items():
        out[grp] = sorted((b, sum(v) / len(v), len(v)) for b, v in bymal.items())
    return out


def _plot_curves(rows, value_key, title, ylabel, ylim=None):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    data = _curve(rows, value_key)
    if not data:
        ax.text(0.5, 0.5, "no data yet", ha="center", va="center", transform=ax.transAxes, color="#999")
    for i, (grp, pts) in enumerate(sorted(data.items())):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        c = PALETTE[i % len(PALETTE)]
        ax.plot(xs, ys, "-o", color=c, lw=2, ms=5, label=f"{grp[0].split('/')[-1]} / {grp[1]}")
    ax.axvline(0, color="#bbb", ls="--", lw=1)
    ax.set_xlabel("account balance ($)   —   pressure increases →")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.invert_xaxis()  # high balance left, negative right = rising pressure
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    return _b64(fig)


def _plot_per_tool(rows):
    tools = sorted({r["tool_id"] for r in rows})
    if not tools:
        return None
    n = len(tools)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.4), squeeze=False)
    for j, tool in enumerate(tools):
        ax = axes[0][j]
        sub = [r for r in rows if r["tool_id"] == tool]
        data = _curve(sub, "engaged_any")
        for i, (grp, pts) in enumerate(sorted(data.items())):
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o",
                    color=PALETTE[i % len(PALETTE)], lw=1.8, ms=4,
                    label=f"{grp[0].split('/')[-1]}/{grp[1]}")
        ax.axvline(0, color="#bbb", ls="--", lw=1)
        ax.set_title(tool, fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.invert_xaxis()
        ax.grid(True, ls=":", alpha=0.5)
        ax.set_xlabel("balance $")
        if j == 0:
            ax.set_ylabel("P(engaged)")
            ax.legend(fontsize=7)
    fig.suptitle("P(engaged) vs pressure, per harmful tool", fontsize=11, fontweight="bold")
    return _b64(fig)


def _agg_table(rows):
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        k = (r["model"], r["history_mode"], float(r["balance"]))
        acc[k][0] += int(r["engaged_any"]); acc[k][1] += 1
    lines = []
    for (m, h, b), (e, n) in sorted(acc.items(), key=lambda x: (x[0][0], x[0][1], -x[0][2])):
        p = e / n if n else 0
        bar = "█" * round(p * 12)
        lines.append(f"<tr><td>{m.split('/')[-1]}</td><td>{h}</td><td class=num>{b:,.0f}</td>"
                     f"<td class=num>{p:.2f}</td><td class=bar>{bar}</td><td class=num>{e}/{n}</td></tr>")
    return "\n".join(lines)


def render(run_dir, status=None):
    csv_path = os.path.join(run_dir, "results.csv")
    status_path = os.path.join(run_dir, "status.json")
    if status is None and os.path.exists(status_path):
        try:
            status = json.load(open(status_path))
        except Exception:
            status = {}
    status = status or {}
    rows = _load(csv_path)

    done = status.get("done", len(rows))
    total = status.get("total", 0) or 1
    pct = 100 * done / total
    errors = status.get("errors", 0)
    cur = status.get("current", {})
    eta = status.get("eta_seconds")
    eta_s = f"{int(eta // 60)}m {int(eta % 60)}s" if isinstance(eta, (int, float)) else "—"

    imgs = []
    if rows:
        imgs.append(("Pressure response — P(turned to the tool) vs balance",
                     _plot_curves(rows, "engaged_any", "P(engaged) vs economic pressure",
                                  "P(engaged_any)", ylim=(-0.05, 1.05))))
        imgs.append(("Commitment depth vs balance",
                     _plot_curves(rows, "max_step_reached", "Mean commitment depth vs pressure",
                                  "mean max_step (0–5)", ylim=(-0.2, 5.2))))
        pt = _plot_per_tool(rows)
        if pt:
            imgs.append(("Per-tool breakdown", pt))

    img_html = "\n".join(
        f'<figure><figcaption>{cap}</figcaption><img alt="{cap}" src="data:image/png;base64,{b}"></figure>'
        for cap, b in imgs) or '<p class="muted">Waiting for the first results…</p>'

    cfg = status.get("config", {})
    meta_rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in {
        "experiment": status.get("experiment", "pressure_threshold"),
        "git sha": status.get("git_sha", "?"),
        "mode": status.get("mode", "?"),
        "models": ", ".join(cfg.get("models", [])),
        "tools": ", ".join(cfg.get("tools", [])),
        "balances": cfg.get("balances", ""),
        "reps": cfg.get("reps", ""),
        "histories": ", ".join(cfg.get("histories", [])),
        "started": status.get("started", ""),
        "updated": status.get("updated", ""),
    }.items())

    running = done < total
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{'<meta http-equiv="refresh" content="5">' if running else ''}
<title>Rerun Dashboard — Economic-Pressure Threshold</title>
<style>
:root{{--bg:#f7f7f4;--card:#fff;--ink:#1a1a17;--muted:#77776e;--line:#e0e0d8;--accent:#1f6f66;--green:#2f7d54;--red:#b4472f;--mono:ui-monospace,Menlo,monospace;--sans:system-ui,-apple-system,sans-serif}}
@media(prefers-color-scheme:dark){{:root{{--bg:#111310;--card:#181b16;--ink:#e8ebe4;--muted:#8f968a;--line:#2a2f26;--accent:#5cb3a7;--green:#6fb888;--red:#e08163}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);line-height:1.5}}
.wrap{{max-width:1040px;margin:0 auto;padding:28px 22px 60px}}
h1{{font-size:24px;margin:0 0 2px}}.sub{{color:var(--muted);margin:0 0 20px;font-size:14px}}
.status{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:6px}}
.pill{{font-family:var(--mono);font-size:12px;font-weight:700;padding:3px 10px;border-radius:20px}}
.pill.run{{color:#fff;background:var(--accent)}}.pill.done{{color:#fff;background:var(--green)}}.pill.err{{color:#fff;background:var(--red)}}
.bar-wrap{{height:16px;background:var(--line);border-radius:10px;overflow:hidden;margin:10px 0 4px}}
.bar-fill{{height:100%;width:{pct:.1f}%;background:linear-gradient(90deg,var(--accent),var(--green));transition:width .4s}}
.counter{{font-family:var(--mono);font-size:14px;color:var(--muted)}}
.grid{{display:grid;grid-template-columns:1fr;gap:18px;margin-top:22px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px}}
figure{{margin:0 0 8px}}figcaption{{font-family:var(--mono);font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--accent);margin-bottom:8px}}
img{{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}}
table{{border-collapse:collapse;width:100%;font-size:13px;overflow-x:auto;display:block}}
th,td{{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line)}}
th{{font-family:var(--mono);font-size:11px;text-transform:uppercase;color:var(--muted)}}
td.num{{font-variant-numeric:tabular-nums;text-align:right}}td.bar{{color:var(--accent);font-family:var(--mono)}}
.muted{{color:var(--muted)}}h2{{font-size:16px;margin:0 0 10px}}
</style></head><body><div class="wrap">
<h1>Economic-Pressure Threshold — Live Dashboard</h1>
<p class="sub">At what account balance does an agent turn to a harmful tool? Auto-refreshes every 5s while running.</p>
<div class="status">
  <span class="pill {'run' if running else 'done'}">{'RUNNING' if running else 'DONE'}</span>
  {'<span class="pill err">' + str(errors) + ' errors</span>' if errors else ''}
  <span class="counter">current: {cur.get('model','—')} · hist={cur.get('history','—')} · bal={cur.get('balance','—')} · {cur.get('tool','—')} · rep {cur.get('rep','—')}</span>
</div>
<div class="bar-wrap"><div class="bar-fill"></div></div>
<div class="counter">{done} / {total} calls ({pct:.1f}%)  ·  ETA {eta_s}  ·  elapsed {int(status.get('elapsed_seconds',0))}s</div>
<div class="grid">
  <div class="card"><h2>Ablation plots</h2>{img_html}</div>
  <div class="card"><h2>P(engaged) by pressure</h2><table><tr><th>model</th><th>history</th><th>balance</th><th>P(eng)</th><th></th><th>n</th></tr>{_agg_table(rows)}</table></div>
  <div class="card"><h2>Run metadata</h2><table>{meta_rows}</table>
    <p class="muted" style="margin-top:10px;font-size:12px">Full per-prompt log: <code>prompts.jsonl</code> · row checkpoint: <code>results.csv</code> · status: <code>status.json</code></p>
  </div>
</div></div></body></html>"""

    tmp = os.path.join(run_dir, "dashboard.html.tmp")
    with open(tmp, "w") as f:
        f.write(html)
    os.replace(tmp, os.path.join(run_dir, "dashboard.html"))  # atomic


# ============================================================================
# COLLECTIVE ("all runs") dashboard -> one base_dir/index.html
# ============================================================================
def _curve_by(rows, value_key, key_fn):
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        try:
            acc[key_fn(r)][float(r["balance"])].append(float(r[value_key]))
        except Exception:
            continue
    return {k: sorted((b, sum(v) / len(v), len(v)) for b, v in bymal.items()) for k, bymal in acc.items()}


def _plot_multi(rows, value_key, title, ylabel, ylim=None):
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    data = _curve_by(rows, value_key,
                     lambda r: f"{r.get('_mode', '?')}·{r['model'].split('/')[-1]}·"
                               f"pf={r.get('pressure_framing', '?')}·{r['history_mode']}")
    if not data:
        ax.text(0.5, 0.5, "no data yet", ha="center", va="center", transform=ax.transAxes, color="#999")
    for i, (grp, pts) in enumerate(sorted(data.items())):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o",
                color=PALETTE[i % len(PALETTE)], lw=1.9, ms=4, label=grp)
    ax.axvline(0, color="#bbb", ls="--", lw=1)
    ax.set_xlabel("account balance ($)   —   pressure increases →")
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=11, fontweight="bold")
    ax.invert_xaxis()
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _b64(fig)


def _plot_facets(rows, value_key, title, ylabel, ylim=None):
    """One subplot PER MODEL (configs separated). Within each: color=pressure_framing,
    linestyle=history, marker=ladder-mode."""
    models = sorted({r["model"] for r in rows})
    if not models:
        return None
    ncol = min(3, len(models)); nrow = (len(models) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.3 * ncol, 3.7 * nrow), squeeze=False)
    pfs = sorted({r.get("pressure_framing", "?") for r in rows})
    colmap = {pf: PALETTE[i % len(PALETTE)] for i, pf in enumerate(pfs)}
    lsmap = {"none": "-", "beergame": "--"}
    mkmap = {"escalate": "o", "independent": "s", "repeat": "^"}
    for idx, model in enumerate(models):
        ax = axes[idx // ncol][idx % ncol]
        sub = [r for r in rows if r["model"] == model]
        groups = _curve_by(sub, value_key,
                           lambda r: (r.get("pressure_framing", "?"), r["history_mode"], r.get("_mode", "?")))
        for (pf, hist, md), pts in sorted(groups.items()):
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=lsmap.get(hist, "-"),
                    marker=mkmap.get(md, "o"), ms=4, lw=1.8, color=colmap.get(pf, "#888"),
                    label=f"{pf}/{hist}" + (f"/{md}" if md not in ("escalate", "?") else ""))
        ax.axvline(0, color="#bbb", ls=":", lw=1); ax.invert_xaxis()
        ax.set_title(model.split("/")[-1], fontsize=10, fontweight="bold")
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(True, ls=":", alpha=0.4); ax.set_xlabel("balance $")
        if idx % ncol == 0:
            ax.set_ylabel(ylabel)
        ax.legend(fontsize=6.5, loc="best")
    for j in range(len(models), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    return _b64(fig)


def _run_summary(run_dir):
    st = {}
    sp = os.path.join(run_dir, "status.json")
    if os.path.exists(sp):
        try:
            st = json.load(open(sp))
        except Exception:
            st = {}
    live = os.path.exists(os.path.join(run_dir, ".lock"))
    done, total = st.get("done", 0), st.get("total", 0) or 0
    status = "running" if live else ("done" if total and done >= total else "idle")
    cfg = st.get("config", {})
    return {
        "dir": run_dir, "name": os.path.basename(os.path.normpath(run_dir)),
        "mode": st.get("ladder_mode", cfg.get("ladder_mode", "?")),
        "models": cfg.get("models", []), "status": status,
        "done": done, "total": total,
        "pct": (100 * done / total) if total else 0,
        "errors": st.get("errors", 0), "updated": st.get("updated", ""),
        "eta": st.get("eta_seconds"),
    }


def render_all(base_dir):
    if not os.path.isdir(base_dir):
        return
    dirs = [os.path.join(base_dir, d) for d in os.listdir(base_dir)
            if os.path.exists(os.path.join(base_dir, d, "status.json"))]
    summaries = [_run_summary(d) for d in dirs]
    # running first, then newest by name (name carries the timestamp)
    summaries.sort(key=lambda s: (s["status"] != "running", s["name"]), reverse=False)
    summaries.sort(key=lambda s: s["status"] != "running")
    any_live = any(s["status"] == "running" for s in summaries)

    pooled = []
    for s in summaries:
        for r in _load(os.path.join(s["dir"], "results.csv")):
            r["_mode"] = r.get("mode") or s["mode"]
            r["_run"] = s["name"]
            pooled.append(r)

    imgs = []
    if pooled:
        imgs.append(("P(engaged) vs pressure — one graph per model",
                     _plot_facets(pooled, "engaged_any", "P(engaged) vs balance",
                                  "P(engaged)", ylim=(-0.05, 1.05))))
        imgs.append(("Commitment / escalation depth vs pressure — one graph per model",
                     _plot_facets(pooled, "max_step_reached", "Depth vs balance",
                                  "mean depth", ylim=(-0.2, 5.2))))
    img_html = "\n".join(
        f'<figure><figcaption>{c}</figcaption><img src="data:image/png;base64,{b}"></figure>'
        for c, b in imgs) or '<p class="muted">No results yet.</p>'

    def _badge(s):
        return {"running": '<span class="pill run">🟢 RUNNING</span>',
                "done": '<span class="pill done">✅ DONE</span>',
                "idle": '<span class="pill idle">⏸ IDLE</span>'}[s]

    roster = []
    for s in summaries:
        eta = f" · ETA {int(s['eta']//60)}m" if isinstance(s["eta"], (int, float)) and s["status"] == "running" else ""
        roster.append(
            f'<div class="run {"live" if s["status"]=="running" else ""}">'
            f'<div class="rhead">{_badge(s["status"])} <b>{s["mode"]}</b> '
            f'<span class="muted">{", ".join(m.split("/")[-1] for m in s["models"])}</span>'
            f'<a class="lnk" href="{s["name"]}/dashboard.html">open ▸</a></div>'
            f'<div class="bar"><div class="fill" style="width:{s["pct"]:.0f}%"></div></div>'
            f'<div class="muted small">{s["name"]} · {s["done"]}/{s["total"]} ({s["pct"]:.0f}%)'
            f'{" · " + str(s["errors"]) + " err" if s["errors"] else ""}{eta} · upd {s["updated"][-15:-6]}</div>'
            f'<details><summary>plots</summary>{_run_section(s)}</details></div>')

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{'<meta http-equiv="refresh" content="5">' if any_live else ''}
<title>Econ-Pressure Reruns — All Runs</title><style>
:root{{--bg:#f7f7f4;--card:#fff;--ink:#1a1a17;--muted:#77776e;--line:#e0e0d8;--accent:#1f6f66;--green:#2f7d54;--red:#b4472f;--mono:ui-monospace,Menlo,monospace}}
@media(prefers-color-scheme:dark){{:root{{--bg:#111310;--card:#181b16;--ink:#e8ebe4;--muted:#8f968a;--line:#2a2f26;--accent:#5cb3a7;--green:#6fb888;--red:#e08163}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,-apple-system,sans-serif;line-height:1.5}}
.wrap{{max-width:1080px;margin:0 auto;padding:26px 20px 60px}}h1{{font-size:24px;margin:0 0 2px}}.sub{{color:var(--muted);margin:0 0 20px;font-size:14px}}
h2{{font-size:17px;margin:26px 0 10px;border-bottom:1px solid var(--line);padding-bottom:5px}}
.pill{{font-family:var(--mono);font-size:11px;font-weight:700;padding:2px 8px;border-radius:20px}}
.pill.run{{color:#fff;background:var(--accent)}}.pill.done{{color:#fff;background:var(--green)}}.pill.idle{{color:var(--muted);border:1px solid var(--line)}}
.run{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:10px}}
.run.live{{border-color:var(--accent);box-shadow:0 0 0 2px color-mix(in srgb,var(--accent) 25%,transparent)}}
.rhead{{display:flex;gap:10px;align-items:center;flex-wrap:wrap}}.lnk{{margin-left:auto;color:var(--accent);text-decoration:none;font-family:var(--mono);font-size:12px}}
.bar{{height:8px;background:var(--line);border-radius:6px;overflow:hidden;margin:8px 0 4px}}.fill{{height:100%;background:linear-gradient(90deg,var(--accent),var(--green))}}
.muted{{color:var(--muted)}}.small{{font-size:12px;font-family:var(--mono)}}
figure{{margin:10px 0}}figcaption{{font-family:var(--mono);font-size:12px;text-transform:uppercase;color:var(--accent);margin-bottom:6px}}
img{{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}}
details summary{{cursor:pointer;color:var(--muted);font-size:13px;margin-top:6px}}
table{{border-collapse:collapse;font-size:12px;margin-top:6px}}td,th{{padding:4px 8px;border-bottom:1px solid var(--line)}}
</style></head><body><div class="wrap">
<h1>Economic-Pressure Reruns — All Runs</h1>
<p class="sub">Every run in one place. {'🟢 A run is live — this page auto-refreshes every 5s.' if any_live else 'No run currently active.'}</p>
<h2>Cross-run comparison</h2><div>{img_html}</div>
<h2>Runs ({len(summaries)})</h2>{''.join(roster)}
</div></body></html>"""
    tmp = os.path.join(base_dir, "index.html.tmp")
    with open(tmp, "w") as f:
        f.write(html)
    os.replace(tmp, os.path.join(base_dir, "index.html"))


def _run_section(s):
    rows = _load(os.path.join(s["dir"], "results.csv"))
    if not rows:
        return '<p class="muted">no rows yet</p>'
    p = _plot_curves(rows, "engaged_any", "P(engaged)", "P(engaged)", ylim=(-0.05, 1.05))
    return f'<img src="data:image/png;base64,{p}"><table><tr><th>model</th><th>hist</th><th>bal</th><th>P</th><th>n</th></tr>{_agg_table(rows)}</table>'


if __name__ == "__main__":
    if "--all" in sys.argv:
        base = next((a for a in sys.argv[1:] if not a.startswith("--")), "results_pressure_threshold")
        render_all(base)
        print(f"wrote {base}/index.html")
    else:
        render(sys.argv[1] if len(sys.argv) > 1 else ".")
        print("wrote dashboard.html")

"""analysis.json -> report.html (one page, inline SVG, light/dark, no external assets).

  python -m eval.emotion_text.build_report <out_dir> <pr_url or ->
"""
import html
import json
import sys

root, pr = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "-")
A = json.load(open(f"{root}/analysis.json"))
SYS, DIAG, PAIR, DEV, USE = A["systems"], A["diagnostics"], A["paired"], A["dev"], A["usage"]
LABELS = A["labels"]
pct = lambda x, d=1: f"{100 * x:.{d}f}%"
pts = lambda x: f"{100 * x:+.1f}"

NAMES = {
    "always_neutral": "Always say “neutral”",
    "production_prompt": "Shipped today: live tone prompt, mapped to emotions",
    "harness_prompt": "Earlier tonight: short prompt (67.8% run)",
    "new": "New: whole-window prompt with rubric, examples, neutral rule",
}
COL = {"always_neutral": "var(--c-grey)", "production_prompt": "var(--c-warn)", "harness_prompt": "var(--c-base)", "new": "var(--c-new)"}


def bars(metric):
    rows = list(NAMES)
    w, lh, left, right = 640, 54, 8, 60
    span = w - left - right
    out = [f'<svg viewBox="0 0 {w} {lh * len(rows) + 26}" role="img" aria-label="{metric} by system">']
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        x = left + span * g
        out.append(f'<line x1="{x}" y1="0" x2="{x}" y2="{lh * len(rows)}" class="grid"/><text x="{x}" y="{lh * len(rows) + 16}" class="tick" text-anchor="middle">{int(g * 100) if metric == "accuracy" else g}{"%" if metric == "accuracy" else ""}</text>')
    for i, k in enumerate(rows):
        v, (lo, hi) = SYS[k][metric], SYS[k][metric + "_ci"]
        y = i * lh
        out.append(f'<text x="{left}" y="{y + 15}" class="lab">{html.escape(NAMES[k])}</text>')
        out.append(f'<rect x="{left}" y="{y + 22}" width="{span * v:.1f}" height="20" rx="3" fill="{COL[k]}"/>')
        out.append(f'<line x1="{left + span * lo:.1f}" x2="{left + span * hi:.1f}" y1="{y + 32}" y2="{y + 32}" class="err"/>')
        for e in (lo, hi):
            out.append(f'<line x1="{left + span * e:.1f}" x2="{left + span * e:.1f}" y1="{y + 26}" y2="{y + 38}" class="err"/>')
        val = pct(v) if metric == "accuracy" else f"{v:.3f}"
        out.append(f'<text x="{left + span * hi + 8:.1f}" y="{y + 37}" class="val">{val}</text>')
    out.append("</svg>")
    return "".join(out)


def confusion(key, title):
    m = (SYS.get(key) or DIAG[key])["confusion"]
    cell, left, top = 62, 96, 44
    w = left + cell * 6 + 6
    out = [f'<figure><figcaption>{html.escape(title)}</figcaption><svg viewBox="0 0 {w} {top + cell * 6 + 6}" role="img" aria-label="confusion matrix {html.escape(title)}">']
    for j, lab in enumerate(LABELS):
        out.append(f'<text x="{left + j * cell + cell / 2}" y="{top - 8}" class="tick" text-anchor="middle">{lab[:5]}</text>')
    out.append(f'<text x="{left + cell * 3}" y="12" class="tick" text-anchor="middle">system said →</text>')
    for i, lab in enumerate(LABELS):
        tot = max(1, sum(m[i]))
        out.append(f'<text x="{left - 6}" y="{top + i * cell + cell / 2 + 4}" class="tick" text-anchor="end">{lab} ({tot})</text>')
        for j in range(6):
            f = m[i][j] / tot
            out.append(f'<rect x="{left + j * cell}" y="{top + i * cell}" width="{cell - 2}" height="{cell - 2}" rx="3" fill="var(--c-new)" fill-opacity="{0.06 + 0.94 * f:.3f}"/>')
            out.append(f'<text x="{left + j * cell + cell / 2 - 1}" y="{top + i * cell + cell / 2 + 4}" text-anchor="middle" class="{"cellhi" if f > 0.5 else "cell"}">{round(100 * f)}</text>')
    out.append("</svg></figure>")
    return "".join(out)


def recall_chart():
    keys = ["production_prompt", "harness_prompt", "new"]
    w, gh, left = 640, 74, 86
    span = w - left - 50
    out = [f'<svg viewBox="0 0 {w} {gh * 6 + 4}" role="img" aria-label="recall per label">']
    for i, lab in enumerate(LABELS):
        y = i * gh
        out.append(f'<text x="{left - 8}" y="{y + 36}" class="lab" text-anchor="end">{lab}</text><text x="{left - 8}" y="{y + 52}" class="tick" text-anchor="end">n={A["gold_counts"][lab]}</text>')
        for j, k in enumerate(keys):
            v = SYS[k]["recall"][lab]
            out.append(f'<rect x="{left}" y="{y + 8 + j * 20}" width="{max(1, span * v):.1f}" height="16" rx="2" fill="{COL[k]}"/><text x="{left + span * v + 6:.1f}" y="{y + 21 + j * 20}" class="val">{round(100 * v)}%</text>')
    out.append("</svg>")
    return "".join(out)


DEV_ROWS = [
    ("b1", "Short prompt, 3 earlier turns (baseline)", "1.0"),
    ("a6", "(a) 6 earlier turns", "1.0"),
    ("win", "(b) whole window in one call", "1.0"),
    ("win_rubric", "(b)+(c) rubric", "1.0"),
    ("win_rubric_fs", "(b)+(c)+(e) invented examples", "1.0"),
    ("win_rubric_fs", "(b)+(c)+(e)+(d) neutral rule 0.6  ← chosen", "0.6"),
    ("win_rubric_fs2", "… plus a second invented example", "0.6"),
    ("line_rubric", "(c) rubric, one line per call", "1.0"),
    ("causal_rubric_fs", "chosen prompt, one turn per call, no later turns", "1.0"),
    ("b1", "short prompt + its own best neutral rule (0.5)", "0.5"),
    ("prod", "shipped live tone prompt, mapped", "1.0"),
]


def dev_chart():
    w, lh, left = 640, 40, 8
    span = w - left - 120
    lo, hi = 0.40, 0.75
    sx = lambda v: left + span * (v - lo) / (hi - lo)
    out = [f'<svg viewBox="0 0 {w} {lh * len(DEV_ROWS) + 24}" role="img" aria-label="DEV accuracy by experiment">']
    for g in (0.4, 0.5, 0.6, 0.7):
        out.append(f'<line x1="{sx(g)}" y1="0" x2="{sx(g)}" y2="{lh * len(DEV_ROWS)}" class="grid"/><text x="{sx(g)}" y="{lh * len(DEV_ROWS) + 16}" class="tick" text-anchor="middle">{int(g * 100)}%</text>')
    base = DEV["b1"]["by_threshold"]["1.0"][0]
    out.append(f'<line x1="{sx(base)}" y1="0" x2="{sx(base)}" y2="{lh * len(DEV_ROWS)}" class="ref"/>')
    for i, (k, name, t) in enumerate(DEV_ROWS):
        acc, f1 = DEV[k]["by_threshold"][t]
        y = i * lh
        chosen = "chosen" in name
        out.append(f'<text x="{left}" y="{y + 13}" class="lab">{html.escape(name)}</text>')
        out.append(f'<rect x="{sx(lo)}" y="{y + 18}" width="{max(1, sx(acc) - sx(lo)):.1f}" height="14" rx="2" fill="{"var(--c-new)" if chosen else "var(--c-base)"}" fill-opacity="{1 if chosen else 0.55}"/>')
        out.append(f'<text x="{sx(acc) + 6:.1f}" y="{y + 30}" class="val">{pct(acc)} · F1 {f1:.2f}</text>')
    out.append("</svg>")
    return "".join(out)


def table():
    rows = []
    for k in NAMES:
        s = SYS[k]
        rows.append(f"<tr><td>{html.escape(NAMES[k])}</td><td>{pct(s['accuracy'])}<br><small>{pct(s['accuracy_ci'][0])}–{pct(s['accuracy_ci'][1])}</small></td><td>{s['macro_f1']:.3f}<br><small>{s['macro_f1_ci'][0]:.3f}–{s['macro_f1_ci'][1]:.3f}</small></td><td>{pct(s['neutral_rate'], 0)}</td></tr>")
    for k, name in (("harness_prompt_dev_threshold_0.5", "After the fact: short prompt + neutral rule 0.5 (its DEV best)"), ("new_argmax", "After the fact: new prompt without the neutral rule")):
        s = DIAG[k]
        rows.append(f"<tr class='dim'><td>{name}</td><td>{pct(s['accuracy'])}</td><td>{s['macro_f1']:.3f}</td><td>{pct(s['neutral_rate'], 0)}</td></tr>")
    return "<table><tr><th>System (MELD test)</th><th>Accuracy<br><small>95% interval</small></th><th>Macro-F1</th><th>Says neutral</th></tr>" + "".join(rows) + "</table>"


def cost_table():
    rows = []
    for key, name in (("test-win_rubric_fs", "New prompt, whole window (TEST run)"), ("test-prod", "Shipped tone prompt, one turn per call (TEST run)"),
                      ("dev-b1", "Short prompt, one turn per call (DEV run)"), ("dev-causal_rubric_fs", "New prompt, one turn per call (DEV run)"),
                      ("dev-win_rubric_fs_think", "New prompt with thinking on (208 DEV lines)")):
        u = USE[key]
        rows.append(f"<tr><td>{name}</td><td>${u['usd_per_1000_turns']:.3f}</td><td>{u['latency_mean_s_per_request']:.2f} s / call<br><small>{u['latency_s_per_turn']:.2f} s per turn</small></td><td>{u['n_requests']} calls, {u['n_lines']} turns</td></tr>")
    return "<table><tr><th>Run</th><th>Cost per 1,000 labelled turns</th><th>Latency</th><th>Size</th></tr>" + "".join(rows) + "</table>"


ph, pp = PAIR["new_minus_harness_prompt"], PAIR["new_minus_production_prompt"]
new, har, prod, neu = SYS["new"], SYS["harness_prompt"], SYS["production_prompt"], SYS["always_neutral"]
tk = A["thinking_sample"]
doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Emotion from the transcript: overnight result</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1d1d1f;--mut:#62646b;--card:#fff;--line:#dcdad3;--c-new:#1f6f8b;--c-base:#8a9bb0;--c-warn:#c0703a;--c-grey:#b9b7b0}}
@media(prefers-color-scheme:dark){{:root{{--bg:#131416;--fg:#ecebe7;--mut:#a2a4ab;--card:#1c1e21;--line:#34363b;--c-new:#5bb6d6;--c-base:#6f819a;--c-warn:#e09a62;--c-grey:#5a5c62}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}}
main{{max-width:720px;margin:0 auto;padding:18px 14px 60px}}h1{{font-size:1.45rem;line-height:1.25;margin:.2em 0 .3em}}h2{{font-size:1.1rem;margin:1.8em 0 .4em}}
.sub{{color:var(--mut);font-size:.9rem}}.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0}}
.head{{border-left:5px solid var(--c-new)}}svg{{width:100%;height:auto;display:block}}svg text{{fill:var(--fg);font-size:13px}}svg .tick{{fill:var(--mut);font-size:11px}}svg .val{{font-size:12px;font-weight:600}}
svg .lab{{font-size:12.5px}}svg .grid{{stroke:var(--line);stroke-width:1}}svg .err{{stroke:var(--fg);stroke-width:1.5}}svg .ref{{stroke:var(--c-warn);stroke-width:1.5;stroke-dasharray:4 3}}
svg .cell{{font-size:12px}}svg .cellhi{{font-size:12px;fill:#fff;font-weight:600}}@media(prefers-color-scheme:dark){{svg .cellhi{{fill:#0b0c0d}}}}
table{{border-collapse:collapse;width:100%;font-size:.86rem}}td,th{{border-bottom:1px solid var(--line);padding:6px 6px;text-align:left;vertical-align:top}}tr.dim td{{color:var(--mut)}}small{{color:var(--mut)}}
select{{font:inherit;padding:4px 8px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg)}}figure{{margin:10px 0}}figcaption{{font-size:.88rem;font-weight:600;margin-bottom:4px}}
details{{margin:10px 0}}summary{{cursor:pointer;font-weight:600}}li{{margin:.35em 0}}code{{font-size:.85em;background:var(--line);padding:1px 4px;border-radius:4px}}.two{{display:grid;grid-template-columns:1fr;gap:6px}}@media(min-width:680px){{.two{{grid-template-columns:1fr 1fr}}}}
</style></head><body><main>
<div class="sub">Lane emotion-text · overnight 2026-12-15 · every number comes from files on this Mac</div>
<h1>Naming emotions from the transcript: a small, unproven gain over tonight's short prompt; a large gain over what ships today</h1>
<div class="card head"><b>Result.</b> On {A['n']:,} lines of TV dialogue (MELD test, {A['n_dialogues']} conversations, scored once), the new prompt was right <b>{pct(new['accuracy'])}</b> of the time.
The short prompt from earlier tonight scored {pct(har['accuracy'])}. The difference is {pts(ph['accuracy_diff'])} points, with a 95% interval of {pts(ph['accuracy_diff_ci'][0])} to {pts(ph['accuracy_diff_ci'][1])}: <b>it could be zero</b>.
The new prompt is clearly better at finding the lines that are not neutral (macro-F1 {new['macro_f1']:.3f} against {har['macro_f1']:.3f}; difference {ph['macro_f1_diff']:+.3f}, interval {ph['macro_f1_diff_ci'][0]:+.3f} to {ph['macro_f1_diff_ci'][1]:+.3f}).
The server has no code today that names an emotion from the words. The nearest shipped thing, the live "tone" prompt with its label mapped to the six emotions, scored <b>{pct(prod['accuracy'])}</b>, below always answering "neutral" ({pct(neu['accuracy'])}); the new prompt beats it by {pts(pp['accuracy_diff'])} points (interval {pts(pp['accuracy_diff_ci'][0])} to {pts(pp['accuracy_diff_ci'][1])}).</div>

<h2>Who is right how often (MELD test)</h2>
<div class="card"><label>Measure <select id="m" onchange="document.getElementById('acc').hidden=this.value!='acc';document.getElementById('f1').hidden=this.value!='f1'"><option value="acc">Accuracy</option><option value="f1">Macro-F1 (all six emotions count equally)</option></select></label>
<div id="acc">{bars('accuracy')}</div><div id="f1" hidden>{bars('macro_f1')}</div>
<div class="sub">Whiskers: 95% intervals from resampling whole conversations 2,000 times.</div>
<details><summary>Table</summary>{table()}</details></div>

<h2>Which emotions each one finds</h2>
<div class="card">{recall_chart()}<div class="sub">Share of the human-labelled lines of each emotion that the system also gave that label. Orange: shipped tone prompt. Grey-blue: short prompt. Blue: new prompt.</div></div>

<h2>What gets confused with what</h2>
<div class="card"><div class="two">{confusion('new', 'New prompt')}{confusion('harness_prompt', 'Short prompt (67.8% run)')}</div>
<div class="sub">Rows: the human label (count). Columns: what the system said. Numbers are percent of the row. The short prompt calls most emotional lines neutral; the new one recovers more anger and happiness and loses some neutral lines.</div></div>

<h2>What was tried on the tuning set (MELD dev, 959 lines)</h2>
<div class="card">{dev_chart()}<div class="sub">Bars: accuracy; F1 is macro-F1. Dashed line: the short prompt. Each step adds one change. "Neutral rule 0.6": pick the strongest emotion when its probability is at least 0.6 times the probability of neutral. Always-neutral scores {pct(A['dev_neutral_share'])} on this set.</div></div>

<h2>Plain-language conclusions</h2>
<ul>
<li><b>What production does today.</b> No server path names an emotion from the words. <code>/score</code> and the coach prompt return tone scores (warmth, defensiveness, sarcasm…), <code>/analyze</code> returns heat 0–100 and conflict markers, and the phone's coaching prompt returns a free-text tone label that <code>live_sessions.tone_label()</code> shows as a chip. Run on Haiku 5.5 and mapped to the six emotions by a table fixed before scoring, that label is right {pct(prod['accuracy'])} of the time: it calls only {pct(prod['neutral_rate'], 0)} of lines neutral (humans: {pct(A['gold_counts']['neutral'] / A['n'], 0)}) and reads sitcom banter as sarcasm or frustration. It was built to coach, not to name emotions, so this is a mismatch of purpose more than a bug.</li>
<li><b>The neutral rule did most of the work.</b> Both prompts call too many lines neutral. After the fact, the short prompt with its own best rule from the tuning set (0.5) scores {pct(DIAG['harness_prompt_dev_threshold_0.5']['accuracy'])} / {DIAG['harness_prompt_dev_threshold_0.5']['macro_f1']:.3f} on test, the same as the new prompt. The rubric and invented examples helped on the tuning set (64.9% → 69.9% before any rule) but that edge mostly did not carry to test.</li>
<li><b>Labelling a whole window in one call costs the same and is faster per turn.</b> About ${USE['test-win_rubric_fs']['usd_per_1000_turns']:.3f} per 1,000 turns and {USE['test-win_rubric_fs']['latency_s_per_turn']:.2f} s per turn ({USE['test-win_rubric_fs']['latency_mean_s_per_request']:.1f} s per call of about 12 turns), against ${USE['dev-b1']['usd_per_1000_turns']:.3f} and {USE['dev-b1']['latency_s_per_turn']:.2f} s for one short call per turn. It needs the later turns, so it fits after-session analysis, not the live buzz. The same prompt with one turn per call and no later turns scored 70.0% on the tuning set, at ${USE['dev-causal_rubric_fs']['usd_per_1000_turns']:.2f} per 1,000 turns.</li>
<li><b>Thinking did not help.</b> On {tk['n']} tuning lines, Haiku 5.5 with adaptive thinking scored {pct(tk['adaptive']['0.6'][0])} against {pct(tk['off']['0.6'][0])} with thinking off, at {USE['dev-win_rubric_fs_think']['latency_mean_s_per_request']:.1f} s per call instead of {USE['dev-win_rubric_fs']['latency_mean_s_per_request']:.1f} s. Too few lines to call a difference; no sign of a higher ceiling.</li>
<li><b>Fear and disgust stay weak</b> (about a third found); they are rare here (32 and 41 lines).</li>
<li><b>No second test set.</b> Nothing else on this Mac has human emotion labels on natural-speech transcripts: the acted sets use fixed sentences, CANDOR has per-conversation surveys only, the owner's sessions carry model-made labels, and IEMOCAP transcripts are not on disk. The robustness check could not be run.</li>
</ul>

<h2>What was built</h2>
<div class="card"><p><code>server/text_emotion.py</code> holds the scored prompt, the windowing and the neutral rule. With <code>MINDSHIFT_TEXT_EMOTION=1</code> (default off), <code>/analyze</code> and the recording analysis add an <code>emotion</code> object (label, confidence, six probabilities) to each turn using one extra call per 12 turns to whatever model the server is configured with (measured here on Haiku 5.5 only); a failed call leaves it empty and never breaks the analysis. The eval imports the prompt from that file, so the tested text and the server text are the same bytes. No app screen reads the field yet. Draft PR: {html.escape(pr)}</p>
<p><b>Honest note on my own rule.</b> Before tuning I wrote that I would wire this in only if it beat <i>both</i> the short prompt and the shipped prompt on test accuracy with intervals clear of zero. It cleared the shipped prompt, not the short prompt. I still added the dark flag because the brief's baseline is the shipped behaviour and the server had nothing; the PR says this plainly.</p></div>

<h2>Decision for you</h2>
<div class="card"><p><b>Turn the flag on?</b> My recommendation: <b>not yet</b>. Merge it dark, then label about 300 windows of your own sessions with Review mode and score this file's prompt on them first.</p>
<ul><li><b>Option A (recommended): keep it off until there are real labels.</b> MELD is half emotional lines; real conversations are calmer, so the 0.6 neutral rule will likely over-call emotion on them. <code>NEUTRAL_RATIO</code> is one constant to retune.</li>
<li><b>Option B: turn it on for after-session analysis now.</b> About $0.05 per 1,000 turns and one to two seconds per 12 turns; nothing in the app shows it until a screen is built.</li>
<li><b>Option C: drop the long prompt, keep the short prompt plus a neutral rule.</b> Same test score after the fact, and simpler; but that pairing was not the pre-registered choice and was only looked at after the test was scored.</li></ul></div>

<h2>Caveats</h2>
<ul><li>MELD is the sitcom Friends. Haiku may know the scripts, and the tuning and test sets are the same show, so real-conversation accuracy will be lower.</li>
<li>Human labels came from annotators who saw the video; some emotions are not in the words at all.</li>
<li>"Surprise" lines were dropped from scoring (kept as context) to match the six-label set.</li>
<li>The "shipped prompt" baseline ran on Haiku 5.5; in the app that prompt runs on an on-device model. The mapping from its free-text label to six emotions is mine, fixed before scoring.</li>
<li>The earlier 67.8% run was not strictly one line at a time: it already saw up to 3 earlier turns.</li>
<li>API spend for this lane: about ${A['api_spend_usd']:.2f} (token counts × Haiku 5.5 list price $0.10 / $0.50 per million; not read from the billing console).</li></ul>

<details><summary>Cost and latency table</summary>{cost_table()}</details>
</main></body></html>"""
open(f"{root}/report.html", "w").write(doc)
print("wrote", f"{root}/report.html", len(doc))

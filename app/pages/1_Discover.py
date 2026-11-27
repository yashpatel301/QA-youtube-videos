"""Discover: find YouTube videos for a topic and add the chosen ones to the current project."""

from html import escape

import streamlit as st
from ui import client
from ui.components import ACTIVE, LANG_NAMES, empty_hero, error, fmt_duration, footer, jobs_panel, setup_page

health, project = setup_page("Discover")
LANGS = health.get("languages") or list(LANG_NAMES)
ss = st.session_state

if not project:
    empty_hero("Create a project first", "Discovered videos are added to a project. Create one from the sidebar.")
    footer(health)
    st.stop()

pid, pname = project["project_id"], project["name"]
st.markdown('<div class="tq-page-title">Discover videos</div>'
            f'<div class="tq-page-sub">Describe what you want to learn. TubeQA searches YouTube for explainers that '
            f'have captions, and you choose which ones to add to <b>{escape(pname)}</b>.</div>', unsafe_allow_html=True)


def _views(n) -> str:
    if not n:
        return ""
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= div:
            return f"{n / div:.1f}".rstrip("0").rstrip(".") + f"{suf} views"
    return f"{n} views"


# ---------------- Search ----------------
with st.container(border=True, key="card_search"):
    with st.form("discover_form", border=False):
        prompt = st.text_area(
            "What do you want to learn?", value=ss.pop("discover_prompt", ""), height=80, max_chars=500,
            placeholder="e.g. How does backpropagation work, with a worked example", label_visibility="collapsed")
        c1, c2 = st.columns([2.2, 1], vertical_alignment="bottom")
        lang = c1.selectbox("Caption language", LANGS, index=LANGS.index("en") if "en" in LANGS else 0,
                            format_func=lambda c: LANG_NAMES.get(c, c))
        go = c2.form_submit_button("Search YouTube", type="primary", use_container_width=True)

if go:
    if len(prompt.strip()) < 3:
        ss.discover = {"error": "Describe what you want to learn, in a few words."}
    else:
        with st.spinner("Searching YouTube and checking captions..."):
            data, err = client.discover(prompt, pid, lang)
        ss.discover = {"error": err} if err else data | {"lang": lang}
        for k in [k for k in ss if str(k).startswith("pick_")]:
            del ss[k]

res = ss.get("discover")
if not res:
    footer(health)
    st.stop()
if "error" in res:
    error(res["error"])
    footer(health)
    st.stop()

results = res["results"]
queries = " · ".join(f"“{escape(q)}”" for q in res["queries"])
st.markdown(f'<div class="tq-meta" style="margin:6px 0 14px">{len(results)} videos with captions · searched for {queries}</div>',
            unsafe_allow_html=True)
if not results:
    empty_hero("No videos with captions found", "Try describing the topic differently, or pick another language.")
    footer(health)
    st.stop()

# Live state: which results are already in the project, and which are being indexed right now
in_project = {v["video_id"] for v in (client.videos(pid)[0] or [])}
jobs = client.jobs(pid)[0] or []
job_by_video = {j["video_id"]: j for j in jobs}  # latest job per video
chosen = [r for r in results if ss.get(f"pick_{r['video_id']}") and r["video_id"] not in in_project
          and job_by_video.get(r["video_id"], {}).get("status") not in ACTIVE]

# ---------------- Selection bar (sticky, above the results) ----------------
with st.container(border=True, key="card_addbar"):
    c1, c2 = st.columns([3, 1.3], vertical_alignment="center")
    c1.markdown(f'<div class="tq-addbar-text"><b>{len(chosen)} selected.</b> Videos are indexed in the background, '
                'about 15 seconds each. You can keep working meanwhile.</div>' if chosen else
                '<div class="tq-addbar-text">Select videos below, then add them to the project.</div>',
                unsafe_allow_html=True)
    add = c2.button(f"Add {len(chosen)} to {pname}" if chosen else f"Add to {pname}", type="primary",
                    disabled=not chosen, use_container_width=True, key="add_selected")
if add:
    data, err = client.submit_jobs([{"url_or_id": r["video_id"], "language": r["caption_lang"], "title": r["title"]}
                                    for r in chosen], pid)
    if err:
        ss.discover_error = err
    else:
        for r in chosen:
            ss.pop(f"pick_{r['video_id']}", None)
    st.rerun()
if ss.get("discover_error"):
    st.markdown(f'<div class="tq-error">{escape(ss.pop("discover_error"))}</div>', unsafe_allow_html=True)

# ---------------- Progress of videos being added ----------------
recent = [j for j in jobs if j["video_id"] in {r["video_id"] for r in results}]
if recent:
    with st.container(border=True, key="card_progress"):
        n_active = sum(j["status"] in ACTIVE for j in recent)
        n_done = sum(j["status"] == "done" for j in recent)
        head = (f"Adding {n_active} video{'s' if n_active > 1 else ''} to {escape(pname)}" if n_active
                else f"{n_done} video{'s' if n_done != 1 else ''} added to {escape(pname)}")
        h1, h2 = st.columns([3, 1.3], vertical_alignment="center")
        h1.markdown(f'<div class="tq-section-label" style="margin:0">{head}</div>', unsafe_allow_html=True)
        if not n_active and n_done and h2.button("Ask about them", type="primary", use_container_width=True):
            ss.sel_video = next(j["video_id"] for j in reversed(recent) if j["status"] == "done")
            st.switch_page("Home.py")
        jobs_panel(pid, compact=False, jobs=recent)

# ---------------- Results grid ----------------
COLS = 3
for start in range(0, len(results), COLS):
    cols = st.columns(COLS, gap="medium")
    for col, r in zip(cols, results[start:start + COLS], strict=False):
        with col, st.container(border=True, key=f"card_res_{r['video_id']}"):
            st.markdown(
                f'<a href="{r["url"]}" target="_blank"><img class="tq-thumb" src="{r["thumbnail"]}" alt=""></a>'
                f'<div class="tq-res-title"><a href="{r["url"]}" target="_blank">{escape(r["title"])}</a></div>'
                f'<div class="tq-res-meta">{escape(r.get("channel") or "")}</div>'
                f'<div class="tq-res-meta">{fmt_duration(r["duration_s"])}'
                f'{" · " + _views(r.get("views")) if r.get("views") else ""}</div>'
                f'<div class="tq-badges"><span class="tq-badge">{LANG_NAMES.get(r["caption_lang"], r["caption_lang"])} '
                f'captions{"" if r["caption_manual"] else " (auto)"}</span></div>',
                unsafe_allow_html=True)
            job = job_by_video.get(r["video_id"])
            if r["video_id"] in in_project:
                st.markdown('<div class="tq-card-state done">In this project</div>', unsafe_allow_html=True)
            elif job and job["status"] in ACTIVE:
                st.markdown('<div class="tq-card-state active"><span class="tq-spinner"></span>Adding… '
                            'see progress above</div>', unsafe_allow_html=True)
            else:
                if job and job["status"] == "error":
                    st.markdown(f'<div class="tq-card-state error">Could not add: {escape(job["message"])}</div>',
                                unsafe_allow_html=True)
                st.checkbox("Select", key=f"pick_{r['video_id']}")

footer(health)

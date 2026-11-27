"""Shared page chrome and small HTML components."""

from html import escape
from pathlib import Path

import streamlit as st

from ui import client

CSS_PATH = Path(__file__).parent / "theme.css"
LANG_NAMES = {"en": "English", "es": "Spanish", "hi": "Hindi", "fr": "French", "de": "German", "pt": "Portuguese"}

NAVY, SLATE, GRID = "#1F3A5F", "#8A99AD", "#E3E6EA"


def fmt_ts(seconds: float) -> str:
    s = int(seconds or 0)
    h, m, s = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_duration(seconds) -> str:
    if not seconds:
        return "–"
    m = int(seconds) // 60
    return f"{m // 60} h {m % 60} min" if m >= 60 else f"{m} min"


PAGES = [("Home.py", "Ask"), ("pages/1_Discover.py", "Discover"),
         ("pages/2_Project.py", "Project")]

# Session keys that belong to the current project and are cleared when it changes
_PROJECT_STATE = ("sel_video", "current_video", "result", "feedback", "summary", "start_time", "discover")


def _switch_project() -> None:
    ss = st.session_state
    ss.project_id = ss["_project_pick"]
    for k in _PROJECT_STATE:
        ss.pop(k, None)


def _project_switcher() -> dict | None:
    """Project select box in the sidebar. Keeps the choice in session_state.project_id across pages."""
    ss = st.session_state
    projects, err = client.projects()
    projects = projects or []
    by_id = {p["project_id"]: p for p in projects}
    if ss.get("project_id") not in by_id:
        ss.project_id = next(iter(by_id), None)
    head = st.container(key="side_head_project")
    h1, h2 = head.columns([1, 1], vertical_alignment="center")
    h1.markdown('<div class="tq-side-title">Project</div>', unsafe_allow_html=True)
    if h2.button("New", key="new_project", type="tertiary", icon=":material/add:", help="Create a project",
                 use_container_width=True):
        new_project_dialog()
    if by_id:
        ss["_project_pick"] = ss.project_id  # re-seed the widget: widget state does not survive page switches
        st.selectbox("Project", list(by_id), key="_project_pick", label_visibility="collapsed",
                     format_func=lambda pid: by_id[pid]["name"], on_change=_switch_project)
    elif err:
        st.markdown(f'<div class="tq-error">{escape(err)}</div>', unsafe_allow_html=True)
    return by_id.get(ss.get("project_id"))


def setup_page(title: str, heading: str | None = None, subtitle: str | None = None) -> tuple[dict, dict | None]:
    """Page config, CSS, sidebar (brand, project, navigation), optional heading.
    Returns (/health payload or {}, current project or None)."""
    st.set_page_config(page_title=f"{title} · TubeQA", page_icon=":material/smart_display:", layout="wide",
                       initial_sidebar_state="expanded")
    # Streamlit marks the active page link only with a generated class, so highlight it by its href
    href = {"Ask": "Home"}.get(title, title)
    active = (f'section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href="{href}"] '
              '{ background: var(--tq-navy-soft) !important; }'
              f'section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][href="{href}"] p '
              '{ color: var(--tq-navy) !important; font-weight: 600; }')
    st.markdown(f"<style>{CSS_PATH.read_text()}{active}</style>", unsafe_allow_html=True)  # read per run
    health, err = client.health()
    health = health or {}
    health["_api_ok"] = err is None
    with st.sidebar:
        st.markdown('<div class="tq-brand">TubeQA</div>'
                    '<div class="tq-brand-sub">Question answering over YouTube video</div>', unsafe_allow_html=True)
        project = _project_switcher()
        if project:
            with st.container(key="side_jobs"):
                jobs_panel(project["project_id"], compact=True)
        for path, label in PAGES:
            st.page_link(path, label=label)
    if heading:
        sub = f'<div class="tq-page-sub">{escape(subtitle)}</div>' if subtitle else '<div style="height:14px"></div>'
        st.markdown(f'<div class="tq-page-title">{escape(heading)}</div>{sub}', unsafe_allow_html=True)
    return health, project


@st.dialog("New project")
def new_project_dialog() -> None:
    st.markdown('<div class="tq-muted">A project has its own video library and its own instructions, '
                'which are applied to every answer.</div>', unsafe_allow_html=True)
    name = st.text_input("Name", placeholder="e.g. Machine learning interview prep", max_chars=80)
    instructions = st.text_area(
        "Instructions (optional)", height=120, max_chars=4000,
        placeholder="e.g. I'm preparing for ML interviews. Keep answers short and mention the key formula when there is one.")
    if st.button("Create project", type="primary", disabled=not name.strip()):
        data, err = client.create_project(name, instructions)
        if err:
            st.markdown(f'<div class="tq-error">{escape(err)}</div>', unsafe_allow_html=True)
        else:
            ss = st.session_state
            ss.project_id = data["project_id"]
            for k in _PROJECT_STATE:
                ss.pop(k, None)
            st.rerun()


def card(title: str | None, body_html: str, extra_class: str = "") -> None:
    head = f"<h4>{escape(title)}</h4>" if title else ""
    st.markdown(f'<div class="tq-card {extra_class}">{head}{body_html}</div>', unsafe_allow_html=True)


def metric_tile(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="sub">{escape(sub)}</div>' if sub else ""
    st.markdown(
        f'<div class="tq-metric"><div class="label">{escape(label)}</div>'
        f'<div class="value">{escape(value)}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def muted(text: str) -> None:
    st.markdown(f'<div class="tq-muted">{escape(text)}</div>', unsafe_allow_html=True)


def empty_state(text: str) -> None:
    st.markdown(f'<div class="tq-empty">{escape(text)}</div>', unsafe_allow_html=True)


def error(text: str) -> None:
    st.markdown(f'<div class="tq-card"><div class="tq-error">{escape(text)}</div></div>', unsafe_allow_html=True)


ACTIVE = ("queued", "fetching", "indexing")


def job_status(j: dict) -> tuple[str, float]:
    """(label, progress 0..1) for an ingest job."""
    if j["status"] == "queued":
        return "Waiting to start", 0.0
    if j["status"] == "fetching":
        return "Fetching transcript", 0.05
    if j["status"] == "indexing":
        frac = j["done"] / j["total"] if j["total"] else 0
        return f"Indexing passage {min(j['done'] + 1, j['total'])} of {j['total']}", 0.1 + 0.9 * frac
    if j["status"] == "done":
        return "Ready", 1.0
    return j.get("message") or "Failed", 1.0


def _render_jobs(jobs: list[dict], compact: bool) -> None:
    active = [j for j in jobs if j["status"] in ACTIVE]
    if compact:
        if not active:
            return
        st.markdown(f'<div class="tq-jobs-title"><span class="tq-spinner"></span>Indexing {len(active)} '
                    f'video{"s" if len(active) > 1 else ""}</div>', unsafe_allow_html=True)
        for j in active:
            label, frac = job_status(j)
            st.progress(frac, text=f"{j['title'][:48]}{'…' if len(j['title']) > 48 else ''} · {label}")
        return
    for j in jobs:
        label, frac = job_status(j)
        cls = {"done": "tq-job-done", "error": "tq-job-error"}.get(j["status"], "tq-job-active")
        spin = '<span class="tq-spinner"></span>' if j["status"] in ACTIVE else ""
        st.markdown(f'<div class="tq-job-row"><div class="tq-job-title">{escape(j["title"])}</div>'
                    f'<div class="{cls}">{spin}{escape(label)}</div></div>', unsafe_allow_html=True)
        if j["status"] in ACTIVE:
            st.progress(frac)


def jobs_panel(project_id: int, compact: bool = True, jobs: list[dict] | None = None) -> list[dict]:
    """Live progress of background indexing for a project. Refreshes every 2 s only while something is running,
    and reruns the whole page when a video finishes, so lists pick it up. The same fragment is always rendered
    (with polling switched off when idle) so its previous output never lingers on screen."""
    ss = st.session_state
    if jobs is None:
        jobs = client.jobs(project_id)[0] or []
    ss["_jobs_done"] = {j["job_id"] for j in jobs if j["status"] not in ACTIVE}
    running = any(j["status"] in ACTIVE for j in jobs)
    first = {"jobs": jobs}

    def live():
        fresh = first.pop("jobs", None)
        if fresh is None:  # a timed refresh
            fresh = client.jobs(project_id)[0] or []
            if compact is False:
                ids = {j["video_id"] for j in jobs}
                fresh = [j for j in fresh if j["video_id"] in ids] or fresh
        finished = {j["job_id"] for j in fresh if j["status"] not in ACTIVE}
        if running and not finished <= ss.get("_jobs_done", set()):
            ss["_jobs_done"] = finished
            st.rerun(scope="app")
        _render_jobs(fresh, compact)

    st.fragment(live, run_every=2 if running else None)()
    return jobs


def footer(health: dict) -> None:
    """System status in the sidebar, shown only when something needs attention."""
    if not health.get("_api_ok"):
        text = "The TubeQA service is not reachable. Check that the api container is running."
    elif not health.get("db"):
        text = "The database is not available."
    elif not health.get("llm_key"):
        text = "No language model API key is set. Add it to .env and restart."
    else:
        return
    with st.sidebar:
        st.markdown(f'<div class="tq-status"><span class="dot bad"></span>{escape(text)}</div>', unsafe_allow_html=True)


def empty_hero(title: str, text: str) -> None:
    st.markdown(f'<div class="tq-empty"><div class="tq-empty-title">{escape(title)}</div>{escape(text)}</div>',
                unsafe_allow_html=True)


@st.dialog("Add a video")
def add_video_dialog(langs: list[str], project: dict | None) -> None:
    """Ingest from YouTube, or from an uploaded subtitle file. On success sets pending_video and reruns."""
    ss = st.session_state
    pid = project["project_id"] if project else None
    if project:
        st.markdown(f'<div class="tq-muted">Adds the video to <b>{escape(project["name"])}</b>.</div>',
                    unsafe_allow_html=True)
    url = st.text_input("YouTube URL or video ID", placeholder="https://www.youtube.com/watch?v=...")
    tab_yt, tab_file = st.tabs(["Fetch transcript", "Upload subtitles"])
    with tab_yt:
        options = ["Auto"] + langs
        lang = st.selectbox("Transcript language", options, key="dlg_lang", index=options.index("en") if "en" in options else 0,
                            format_func=lambda c: "Auto (first available)" if c == "Auto" else LANG_NAMES.get(c, c))
        if st.button("Add video", type="primary", disabled=not url.strip(), key="dlg_ingest"):
            data, err = client.submit_jobs([{"url_or_id": url, "language": None if lang == "Auto" else lang}], pid)
            if err:
                st.markdown(f'<div class="tq-error">{escape(err)}</div>', unsafe_allow_html=True)
            else:
                ss.flash = "Indexing started. The video appears in the list when it's ready."
                st.rerun()
    with tab_file:
        st.markdown('<div class="tq-muted">Use this if YouTube blocks transcript requests. '
                    'Download the captions as SRT or VTT and upload them here.</div>', unsafe_allow_html=True)
        sub_file = st.file_uploader("Subtitle file", type=["srt", "vtt"], label_visibility="collapsed")
        sub_lang = st.selectbox("Subtitle language", langs, key="dlg_sub_lang", format_func=lambda c: LANG_NAMES.get(c, c))
        if st.button("Upload and index", type="primary", disabled=not (sub_file and url.strip()), key="dlg_upload"):
            with st.spinner("Indexing subtitles..."):
                data, err = client.ingest_file(url, sub_lang, sub_file.name, sub_file.getvalue(), project_id=pid)
            if err:
                st.markdown(f'<div class="tq-error">{escape(err)}</div>', unsafe_allow_html=True)
            else:
                ss.sel_video, ss.flash = data["video_id"], f"Added {data['title']}"
                st.rerun()


def html_table(columns: list[str], rows: list[list], numeric: set[int] | None = None) -> str:
    numeric = numeric or set()
    head = "".join(f'<th class="{"num" if i in numeric else ""}">{escape(c)}</th>' for i, c in enumerate(columns))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"num" if i in numeric else ""}">{escape(str(v))}</td>' for i, v in enumerate(r)) + "</tr>"
        for r in rows
    )
    return f'<table class="tq-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'

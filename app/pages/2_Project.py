"""Project: instructions and video library of the current project."""

from html import escape

import streamlit as st
from ui import client
from ui.components import LANG_NAMES, add_video_dialog, empty_hero, error, fmt_duration, footer, setup_page

health, project = setup_page("Project")
LANGS = health.get("languages") or list(LANG_NAMES)
ss = st.session_state

if not project:
    empty_hero("No projects yet", "Create a project from the sidebar. Each project has its own videos and instructions.")
    footer(health)
    st.stop()

pid = project["project_id"]
n = project["n_videos"]


@st.dialog("Rename project")
def rename_dialog() -> None:
    name = st.text_input("Name", value=project["name"], max_chars=80)
    if st.button("Save", type="primary", disabled=not name.strip()):
        _, err = client.update_project(pid, name=name)
        if err:
            st.markdown(f'<div class="tq-error">{escape(err)}</div>', unsafe_allow_html=True)
        else:
            ss.proj_flash = "Project renamed"
            st.rerun()


@st.dialog("Delete project")
def delete_dialog() -> None:
    st.markdown(f'<div class="tq-muted">Delete <b>{escape(project["name"])}</b>? Its video list and instructions are '
                'removed. The indexed videos are kept, so other projects that use them are not affected.</div>',
                unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    c1, c2, _ = st.columns([1.3, 1, 1.5])
    if c1.button("Delete project", type="primary", key="confirm_delete", use_container_width=True):
        _, err = client.delete_project(pid)
        if err:
            st.markdown(f'<div class="tq-error">{escape(err)}</div>', unsafe_allow_html=True)
        else:
            for k in ("project_id", "sel_video", "result", "summary", "discover"):
                ss.pop(k, None)
            st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


h1, h2 = st.columns([4, 1.4], vertical_alignment="center")
h1.markdown(f'<div class="tq-eyebrow">Project</div><div class="tq-page-title">{escape(project["name"])}</div>'
            f'<div class="tq-page-sub" style="margin-bottom:0">{n} video{"" if n == 1 else "s"} · created '
            f'{str(project["created_at"])[:10]}</div>', unsafe_allow_html=True)
b1, b2 = h2.columns(2)
if b1.button("Rename", icon=":material/edit:", use_container_width=True):
    rename_dialog()
if b2.button("Delete", icon=":material/delete:", key="open_delete", use_container_width=True):
    delete_dialog()
st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

if ss.get("flash"):
    ss.proj_flash = ss.pop("flash")
if ss.get("proj_flash"):
    st.markdown(f'<div class="tq-positive" style="margin-bottom:10px">{escape(ss.pop("proj_flash"))}</div>',
                unsafe_allow_html=True)

left, right = st.columns([62, 38], gap="large")

# ---------------- Videos ----------------
with left, st.container(border=True, key="card_videos"):
    c1, c2, c3 = st.columns([3, 1.2, 1.2], vertical_alignment="center")
    c1.markdown('<div class="tq-section-label" style="margin:0">Videos</div>', unsafe_allow_html=True)
    if c2.button("Discover", icon=":material/travel_explore:", use_container_width=True):
        st.switch_page("pages/1_Discover.py")
    if c3.button("Add by link", icon=":material/add:", use_container_width=True):
        add_video_dialog(LANGS, project)

    videos, err = client.videos(pid)
    if err:
        error(err)
    elif not videos:
        st.markdown('<div class="tq-hint">No videos yet. Use Discover to find some on a topic, '
                    'or add one by its YouTube link.</div>', unsafe_allow_html=True)
    else:
        for v in videos:
            row = st.container(key=f"vrow_{v['video_id']}")
            r1, r2 = row.columns([5, 1], vertical_alignment="center")
            meta = " · ".join(x for x in [v.get("channel"), LANG_NAMES.get(v["language"], v["language"]),
                                          fmt_duration(v.get("duration_s"))] if x and x != "–")
            r1.markdown(f'<div class="tq-res-title" style="margin:0"><a href="https://www.youtube.com/watch?v='
                        f'{v["video_id"]}" target="_blank">{escape(v["title"])}</a></div>'
                        f'<div class="tq-res-meta">{escape(meta)}</div>', unsafe_allow_html=True)
            if r2.button("Remove", key=f"rm_{v['video_id']}", type="tertiary", use_container_width=True,
                         help="Remove from this project. The video stays indexed for other projects."):
                _, rerr = client.remove_from_project(pid, v["video_id"])
                ss.proj_flash = rerr or f"Removed {v['title']}"
                if ss.get("sel_video") == v["video_id"]:
                    ss.pop("sel_video", None)
                st.rerun()

# ---------------- Instructions + settings ----------------
with right:
    with st.container(border=True, key="card_instructions"):
        st.markdown('<div class="tq-section-label">Instructions</div>'
                    '<div class="tq-muted" style="margin-bottom:8px">Applied to every answer in this project, for '
                    'example who you are, what to focus on, and how long answers should be. Answers still come only '
                    'from the transcripts.</div>', unsafe_allow_html=True)
        # A form sends the text and the click together, so Save works straight after typing
        with st.form(f"instr_form_{pid}", border=False):
            text = st.text_area("Instructions", value=project["instructions"], height=180, max_chars=4000,
                                label_visibility="collapsed", key=f"instr_{pid}",
                                placeholder="e.g. I'm a beginner. Explain terms simply and keep answers under 4 sentences.")
            c1, c2 = st.columns([1, 2.6], vertical_alignment="center")
            saved = c1.form_submit_button("Save", type="primary", use_container_width=True)
            status = c2.empty()
        if saved:
            with status, st.spinner("Saving..."):
                _, uerr = client.update_project(pid, instructions=text)
            status.markdown(f'<div class="tq-error">{escape(uerr)}</div>' if uerr else
                            '<div class="tq-positive">Saved. New answers will follow these instructions.</div>',
                            unsafe_allow_html=True)

footer(health)

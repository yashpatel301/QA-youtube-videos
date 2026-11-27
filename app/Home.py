"""TubeQA: Ask page."""

from html import escape

import streamlit as st
from ui import client
from ui.components import (
    LANG_NAMES,
    add_video_dialog,
    empty_hero,
    error,
    fmt_duration,
    fmt_ts,
    footer,
    setup_page,
)

health, project = setup_page("Ask")
LANGS = health.get("languages") or list(LANG_NAMES)
ss = st.session_state
for k, v in {"start_time": 0, "result": None, "feedback": None, "summary": None,
             "current_video": None, "flash": None}.items():
    ss.setdefault(k, v)


def seek(seconds: float) -> None:
    ss.start_time = int(seconds)


def jump(video_id: str, seconds: float) -> None:
    """Open another video of the project at a cited moment, keeping the current answer on screen."""
    ss.sel_video, ss.start_time, ss.keep_result = video_id, int(seconds), True


def pick_video() -> None:
    ss.sel_video = ss["video_select"]


def send_feedback(value: int) -> None:
    _, err = client.feedback(ss.result["request_id"], value)
    ss.feedback = "error" if err else value


def find_videos(question: str) -> None:
    ss.discover_prompt = question


# ---------------- No project ----------------
if not project:
    empty_hero("Create a project", "Projects keep a library of videos and instructions together. "
               "Create one from the sidebar to get started.")
    footer(health)
    st.stop()

pid = project["project_id"]

# ---------------- Sidebar: this project's videos ----------------
videos, videos_err = client.videos(pid)
videos = videos or []
by_id = {v["video_id"]: v for v in videos}

with st.sidebar:
    vh = st.container(key="side_head_videos")
    head, add = vh.columns([1, 1], vertical_alignment="center")
    head.markdown('<div class="tq-side-title">Videos</div>', unsafe_allow_html=True)
    if add.button("Add", key="open_add", type="tertiary", icon=":material/add:", help="Add a video by link",
                  use_container_width=True):
        add_video_dialog(LANGS, project)
    if ss.flash:
        st.markdown(f'<div class="tq-positive" style="margin:0 0 6px 4px">{escape(ss.flash)}</div>',
                    unsafe_allow_html=True)
        ss.flash = None
    if videos:
        if ss.get("sel_video") not in by_id:  # default: the first English video
            ss.sel_video = next((v for v, row in by_id.items() if row["language"] == "en"), next(iter(by_id)))
        ss["video_select"] = ss.sel_video
        video_id = st.radio("Video", options=list(by_id), key="video_select", label_visibility="collapsed",
                            format_func=lambda vid: by_id[vid]["title"], on_change=pick_video)
    else:
        video_id = None
        st.markdown(f'<div class="tq-muted" style="margin-left:4px">{escape(videos_err or "No videos yet.")}</div>',
                    unsafe_allow_html=True)

# Reset per-video state when the selection changes (a citation jump keeps the answer)
if video_id != ss.current_video:
    keep = ss.pop("keep_result", False)
    ss.current_video, ss.summary = video_id, None
    if not keep:
        ss.start_time, ss.result, ss.feedback = 0, None, None

# ---------------- Empty project ----------------
if not video_id:
    if videos_err:
        error(videos_err)
    empty_hero(f"{project['name']} has no videos yet",
               "Find videos on a topic with Discover, or add one by its YouTube link. TubeQA indexes the transcript "
               "so you can ask questions in English, Spanish, Hindi, French, German or Portuguese.")
    c1, c2, _ = st.columns([1.2, 1.2, 4])
    if c1.button("Discover videos", type="primary", use_container_width=True):
        st.switch_page("pages/1_Discover.py")
    if c2.button("Add by link", use_container_width=True):
        add_video_dialog(LANGS, project)
    footer(health)
    st.stop()

# ---------------- Video header ----------------
video = by_id[video_id]
meta = [video.get("channel"), f"{LANG_NAMES.get(video['language'], video['language'])} transcript",
        fmt_duration(video.get("duration_s")) if video.get("duration_s") else None,
]
st.markdown(f'<div class="tq-eyebrow">{escape(project["name"])}</div>'
            f'<div class="tq-page-title">{escape(video["title"])}</div>'
            f'<div class="tq-video-meta">{"".join(f"<span>{escape(m)}</span>" for m in meta if m)}</div>',
            unsafe_allow_html=True)

left, right = st.columns([57, 43], gap="large")

# ----- Left: player + chapters -----
with left:
    st.video(f"https://www.youtube.com/watch?v={video_id}", start_time=ss.start_time)
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    with st.container(border=True, key="card_chapters"):
        summary = ss.summary
        if summary and "bullets" in summary:
            st.markdown('<div class="tq-section-label">Chapters</div>', unsafe_allow_html=True)
            for i, b in enumerate(summary["bullets"]):
                c1, c2 = st.columns([1, 6.5], vertical_alignment="top")
                c1.button(fmt_ts(b["start_s"]), key=f"sum_{i}", on_click=seek, args=(b["start_s"],),
                          help="Jump to this point in the video", use_container_width=True)
                c2.markdown(f'<div class="tq-chapter">{escape(b["text"])}</div>', unsafe_allow_html=True)
        else:
            c1, c2 = st.columns([3, 1.3], vertical_alignment="center")
            c1.markdown('<div class="tq-section-label">Chapters</div>'
                        '<div class="tq-muted">An outline of the video with clickable timestamps.</div>',
                        unsafe_allow_html=True)
            if c2.button("Generate", key="gen_chapters", use_container_width=True):
                with st.spinner("Reading the transcript..."):
                    data, err = client.summary(video_id)
                ss.summary = data if not err else {"error": err}
                st.rerun()
            if summary and "error" in summary:
                st.markdown(f'<div class="tq-error">{escape(summary["error"])}</div>', unsafe_allow_html=True)

# ----- Right: ask + answer -----
with right:
    with st.container(border=True, key="card_ask"):
        s1, s2 = st.columns([3, 1.6], vertical_alignment="center")
        scope = s1.segmented_control("Ask about", ["This video", "Whole project"], default="This video", key="scope",
                                     label_visibility="collapsed")
        scope = scope or "This video"
        if project.get("instructions"):
            s2.markdown(f'<div class="tq-instr-badge" title="{escape(project["instructions"])}">'
                        'Project instructions on</div>', unsafe_allow_html=True)
        with st.form("ask_form", clear_on_submit=False, border=False):
            placeholder = ("What is the main idea in the first five minutes?" if scope == "This video"
                           else "Which videos explain this topic, and how do they differ?")
            question = st.text_area("Your question", height=96, placeholder=placeholder, label_visibility="collapsed")
            c1, c2 = st.columns([2.2, 1], vertical_alignment="bottom")
            answer_lang = c1.selectbox(
                "Answer in", ["Auto"] + LANGS,
                format_func=lambda c: "Same as question" if c == "Auto" else LANG_NAMES.get(c, c),
            )
            submitted = c2.form_submit_button("Ask", type="primary", use_container_width=True)
    if submitted:
        if not question.strip():
            ss.result, ss.feedback = {"error": "Please enter a question."}, None
        else:
            with st.spinner("Searching the transcript..." if scope == "This video" else "Searching the project..."):
                data, err = client.ask(video_id if scope == "This video" else None, question,
                                       None if answer_lang == "Auto" else answer_lang, pid)
            ss.result, ss.feedback = (data | {"question": question} if not err else {"error": err}), None

    res = ss.result
    if res is None:
        pass
    elif "error" in res:
        error(res["error"])
    else:
        multi = res.get("scope") == "project"
        with st.container(border=True, key="card_answer"):
            where = "across the project" if multi else "about this video"
            st.markdown(f'<div class="tq-question">You asked {where}: <b>{escape(res.get("question", ""))}</b></div>',
                        unsafe_allow_html=True)
            if res["refused"]:
                st.markdown(f'<div class="tq-answer refused">{escape(res["answer"])}</div>', unsafe_allow_html=True)
            else:  # Markdown, so bullet lists render; "$" escaped so amounts aren't read as LaTeX
                st.container(key="answer_md").markdown(res["answer"].replace("$", "\\$"))

            cites = res["citations"]
            if cites:
                st.markdown('<div class="tq-section-label" style="margin-top:16px">Sources</div>',
                            unsafe_allow_html=True)
                if multi:
                    for i, c in enumerate(cites[:8]):
                        c1, c2 = st.columns([1, 5], vertical_alignment="center")
                        c1.button(fmt_ts(c["start_s"]), key=f"cite_{i}", on_click=jump,
                                  args=(c["video_id"], c["start_s"]), use_container_width=True,
                                  help="Open this video at this moment")
                        c2.markdown(f'<div class="tq-source-title">{escape(c.get("title") or c["video_id"])}</div>',
                                    unsafe_allow_html=True)
                else:
                    cols = st.columns(6)
                    for i, c in enumerate(cites[:6]):
                        cols[i].button(fmt_ts(c["start_s"]), key=f"cite_{i}", on_click=seek, args=(c["start_s"],),
                                       help="Jump to this point in the video", use_container_width=True)
                with st.expander("Read the cited passages"):
                    st.markdown("".join(
                        f'<div class="tq-excerpt"><b>{fmt_ts(c["start_s"])}–{fmt_ts(c["end_s"])}</b>'
                        f'{" · " + escape(c["title"]) if multi and c.get("title") else ""}<br>{escape(c["text"])}</div>'
                        for c in cites), unsafe_allow_html=True)

            lang_note = LANG_NAMES.get(res["question_lang"], res["question_lang"])
            meta_line = f'Answered in {res["total_ms"] / 1000:.1f} s · {lang_note}'
            if not res["refused"]:
                f0, f1, f2 = st.columns([5, 0.75, 0.75], vertical_alignment="center")
                thanks = " · Thanks for your feedback" if ss.feedback in (1, -1) else ""
                f0.markdown(f'<div class="tq-meta">{meta_line}{thanks}</div>', unsafe_allow_html=True)
                f1.button("", key="fb_yes", icon=":material/thumb_up:", on_click=send_feedback, args=(1,),
                          help="Helpful", type="primary" if ss.feedback == 1 else "secondary", use_container_width=True)
                f2.button("", key="fb_no", icon=":material/thumb_down:", on_click=send_feedback, args=(-1,),
                          help="Not helpful", type="primary" if ss.feedback == -1 else "secondary",
                          use_container_width=True)
                if ss.feedback == "error":
                    st.markdown('<div class="tq-error">Could not save feedback.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="tq-meta">{meta_line}</div>', unsafe_allow_html=True)
                st.markdown('<div class="tq-muted" style="margin-top:10px">Not covered here. TubeQA can look for '
                            'videos that do cover it.</div>', unsafe_allow_html=True)
                if st.button("Find videos on this topic", key="find_videos", icon=":material/travel_explore:",
                             on_click=find_videos, args=(res.get("question", ""),)):
                    st.switch_page("pages/1_Discover.py")

footer(health)

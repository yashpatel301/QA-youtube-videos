"""Projects: named collections of videos with their own instructions (like a Claude project)."""

from tubeqa.db import execute, fetch_all, fetch_one
from tubeqa.errors import TubeQAError

MAX_INSTRUCTIONS = 4000


def list_projects() -> list[dict]:
    return fetch_all("""SELECT p.project_id, p.name, p.instructions, p.created_at,
                               (SELECT count(*) FROM project_videos pv WHERE pv.project_id = p.project_id) AS n_videos
                        FROM projects p ORDER BY p.created_at, p.project_id""")


def get_project(project_id: int) -> dict:
    row = fetch_one("""SELECT p.project_id, p.name, p.instructions, p.created_at,
                              (SELECT count(*) FROM project_videos pv WHERE pv.project_id = p.project_id) AS n_videos
                       FROM projects p WHERE p.project_id = :p""", p=project_id)
    if not row:
        raise TubeQAError("Project not found.", status=404)
    return row


def _clean(name: str | None, instructions: str | None) -> tuple[str | None, str | None]:
    if name is not None:
        name = name.strip()
        if not name:
            raise TubeQAError("A project needs a name.")
        if len(name) > 80:
            raise TubeQAError("Keep the project name under 80 characters.")
    if instructions is not None:
        instructions = instructions.strip()
        if len(instructions) > MAX_INSTRUCTIONS:
            raise TubeQAError(f"Keep the instructions under {MAX_INSTRUCTIONS:,} characters.")
    return name, instructions


def create_project(name: str, instructions: str = "") -> dict:
    name, instructions = _clean(name, instructions or "")
    row = fetch_one("INSERT INTO projects (name, instructions) VALUES (:n, :i) RETURNING project_id",
                    n=name, i=instructions)
    return get_project(row["project_id"])


def update_project(project_id: int, name: str | None = None, instructions: str | None = None) -> dict:
    get_project(project_id)
    name, instructions = _clean(name, instructions)
    if name is not None:
        execute("UPDATE projects SET name=:n WHERE project_id=:p", n=name, p=project_id)
    if instructions is not None:
        execute("UPDATE projects SET instructions=:i WHERE project_id=:p", i=instructions, p=project_id)
    return get_project(project_id)


def delete_project(project_id: int) -> None:
    """Removes the project and its video list. The indexed videos stay, so other projects can keep using them."""
    if not execute("DELETE FROM projects WHERE project_id=:p", p=project_id):
        raise TubeQAError("Project not found.", status=404)


def video_ids(project_id: int) -> list[str]:
    return [r["video_id"] for r in fetch_all(
        "SELECT video_id FROM project_videos WHERE project_id=:p ORDER BY added_at", p=project_id)]


def add_video(project_id: int, video_id: str) -> None:
    get_project(project_id)
    execute("""INSERT INTO project_videos (project_id, video_id) VALUES (:p, :v)
               ON CONFLICT DO NOTHING""", p=project_id, v=video_id)


def remove_video(project_id: int, video_id: str) -> bool:
    return execute("DELETE FROM project_videos WHERE project_id=:p AND video_id=:v", p=project_id, v=video_id) > 0

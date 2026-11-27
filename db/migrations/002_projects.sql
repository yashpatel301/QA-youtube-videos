-- Projects: a named collection of videos with its own instructions (like a Claude project).
-- Idempotent: applied on every API start.
CREATE TABLE IF NOT EXISTS projects (
  project_id    SERIAL PRIMARY KEY,
  name          TEXT NOT NULL,
  instructions  TEXT NOT NULL DEFAULT '',
  created_at    TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS project_videos (
  project_id  INT  REFERENCES projects(project_id) ON DELETE CASCADE,
  video_id    TEXT REFERENCES videos(video_id) ON DELETE CASCADE,
  added_at    TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (project_id, video_id)
);

ALTER TABLE requests ADD COLUMN IF NOT EXISTS project_id INT;
ALTER TABLE requests ADD COLUMN IF NOT EXISTS scope TEXT;   -- 'video' | 'project'

-- First run on an existing database: put every video already ingested into a starter project.
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM projects) THEN
    INSERT INTO projects (name, instructions) VALUES ('Deep learning basics', '');
    INSERT INTO project_videos (project_id, video_id)
      SELECT (SELECT min(project_id) FROM projects), video_id FROM videos;
  END IF;
END $$;

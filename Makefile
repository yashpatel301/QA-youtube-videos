# All Python targets run inside the `api` container, so no local Python install is needed.
EXEC = docker compose exec api
# batch jobs wait out per-minute rate limits instead of failing
BATCH = docker compose exec -e LLM_MAX_RETRIES=10 api
CONFIG ?= v2_multilingual
A ?= v1_translate
B ?= v2_multilingual

.PHONY: up down logs seed eval compare draft simulate export test lint reset-db

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api ui

seed:
	$(EXEC) python scripts/seed_videos.py

eval:
	$(BATCH) python -m eval.run --config $(CONFIG)

compare:
	$(EXEC) python -m eval.compare --a $(A) --b $(B)

draft:
	$(BATCH) python -m eval.draft_questions

simulate:
	$(BATCH) python scripts/simulate_traffic.py

export:
	$(EXEC) python scripts/export_csv.py

test:
	$(EXEC) pytest -q

lint:
	$(EXEC) ruff check .

# Drops all data and re-runs db/init.sql
reset-db:
	docker compose down -v
	docker compose up -d --build

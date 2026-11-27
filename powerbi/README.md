# Power BI: TubeQA Model Health

## Connect

1. Generate data: `make seed`, `make eval CONFIG=v1_translate`, `make eval CONFIG=v2_multilingual`, `make simulate`.
2. In Power BI Desktop, go to **Get Data → PostgreSQL database**. Use server `localhost:5432` (or your `DB_PORT`), database `tubeqa`, user and password `tubeqa`, and **Import** mode.
3. Load the tables `requests`, `eval_runs` and `eval_items`, and the views `vw_requests_daily`, `vw_lang_pair` and `vw_eval_summary`.

If the PostgreSQL connector isn't available, run `make export` and load `exports/*.csv`.

## Model

- A date table (`CALENDAR`), marked as the date table, related to `requests[created_at]` (date part).
- A config dimension (distinct `config_version`).
- Auto date/time turned off.

## Measures (starting point)

```DAX
Questions = COUNTROWS(requests)
Answer Accuracy = AVERAGE(requests[judge_score])
Refusal Rate = DIVIDE(CALCULATE(COUNTROWS(requests), requests[refused] = TRUE()), [Questions])
Thumbs-up Rate = DIVIDE(CALCULATE(COUNTROWS(requests), requests[feedback] = 1),
                        CALCULATE(COUNTROWS(requests), NOT ISBLANK(requests[feedback])))
p95 Latency (ms) = PERCENTILEX.INC(requests, requests[total_ms], 0.95)
Cost per Answer = DIVIDE(SUM(requests[cost_usd]), [Questions])
Accuracy Δ vs prev week = [Answer Accuracy] - CALCULATE([Answer Accuracy], DATEADD('Date'[Date], -7, DAY))
```

## Pages

1. **Overview:** 5 KPI cards and a daily accuracy trend. The planted regression (top_k = 1) shows as a dip on days 15–17.
2. **Config comparison:** v1 vs. v2 from `vw_eval_summary`, with CIs as error bars.
3. **Language pairs:** a question_lang × video_lang accuracy matrix on a navy sequential scale.
4. **Failures:** low judge-score requests, with drill-through to the question, answer and cited chunks.

Palette (same as the app): navy `#1F3A5F`, slate `#8A99AD`, gridlines `#E3E6EA`, on a white background.

Save the report as `powerbi/TubeQA_Model_Health.pbix` and add screenshots here.

`requests.project_id` and `requests.scope` (`video` or `project`) let you slice usage by project and by question scope.

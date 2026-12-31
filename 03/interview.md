---
title: Analytics Technical Interview
permalink: /03/interview/
---

# Analytics Technical Interview

Practice explaining one decision at a time as you write SQL. Start with the unit of observation, the date boundaries and an example that could fool your query.

## Case study on a decline in `product_event`

> Fewer people use a valuable mobile app feature each day. Explain how you would investigate the decline in daily users.

> Alternatively, a product leader suspects that a popular feature hurts the product overall. Describe the evidence that would change your recommendation.

<details>
<summary>Compare your investigation with one approach</summary>

1. Define a daily user before counting accounts that trigger `product_event`. Compare distinct users with accounts eligible to use the feature. A drop in daily users can reflect a smaller eligible population.
2. Establish the size and timing of the decline. Compare matching weekdays and check for a sudden step, gradual change or ordinary variation.
3. Split by app version, device, locale and stage in the user lifecycle. Check both the size and usage rate of each group.
4. Trace one event from the app through the server to the reporting table. Check delivery delays, missing identifiers and changes in event names.
5. Compare the steps immediately before and after the event. Stable checkouts alongside falling checkout clicks warrant a look at click tracking.
6. Match the dates against releases, feature flags, marketing spend and support tickets. Identify a proxy for changes the team never measured directly.
7. For a material incident, open a report with the current evidence at the top. Identify the driver, approver, contributors and people who need updates. Agree on where and when to post updates.
8. For a tracking failure, repair the pipeline and test that the event reaches the report. For a product regression, compare a targeted fix with rolling back the change.
9. Flag planned releases that carry the same risk. For the alternative prompt, randomly assign feature access and compare retention between the groups. People who choose the feature may already have stronger reasons to stay.

</details>

## SQL screener

The DuckDB examples assume text IDs, UTC timestamps and a database session set to UTC. Each week starts on Monday and ends just before the next Monday.

Each table shows an example row or two. The interview supplies the schema, so explain the expected results before opening each answer.

### Tables

`activity` records one event per row, including events outside any organization.

| user_id | event_ts | event | view | org_id |
| --- | --- | --- | --- | --- |
| 0a1324bcf9901 | 2022-01-04 09:01:53 | context_noun_action | url_or_view | NULL |

`membership` records each addition of a user to an organization.

| org_id | user_id | added_ts |
| --- | --- | --- |
| bace14af | bfce917ae | 2022-01-04 09:01:53 |

`organizations` has one row per organization with class `free`, `smb`, `enterprise`, `edu` or `non-profit`.

| org_id | class |
| --- | --- |
| 0a1434bfae | free |
| bace14af | enterprise |

### 1a. Top 10 growing organizations

> Find the top 10 organizations by distinct users added last calendar month. Count each user once per organization, even if they rejoined.

<details>
<summary>Compare filters, counts and ties</summary>

```sql
SELECT org_id, COUNT(DISTINCT user_id) AS num_added
FROM membership
WHERE added_ts >= date_trunc('month', CURRENT_DATE) - INTERVAL '1 month'
  AND added_ts <  date_trunc('month', CURRENT_DATE)
  AND org_id IS NOT NULL AND user_id IS NOT NULL
GROUP BY org_id
ORDER BY num_added DESC, org_id
LIMIT 10;
```

For a report run in January 2026, only December 2025 qualifies. Filtering on month number alone would include every December. The second sort key breaks ties consistently at position 10.

</details>

### 1b. Top 9 plus “Other”

> Keep the first nine organizations and combine all remaining counts into a tenth row called “Other”.

<details>
<summary>Compare the top nine with the monthly total</summary>

```sql
WITH additions AS (
    SELECT org_id, COUNT(DISTINCT user_id) AS num_added
    FROM membership
    WHERE added_ts >= date_trunc('month', CURRENT_DATE) - INTERVAL '1 month'
      AND added_ts <  date_trunc('month', CURRENT_DATE)
      AND org_id IS NOT NULL AND user_id IS NOT NULL
    GROUP BY org_id
), ranked AS (
    SELECT org_id, num_added,
           ROW_NUMBER() OVER (ORDER BY num_added DESC, org_id) AS position
    FROM additions
)
SELECT org_id, num_added, position
FROM ranked
WHERE position <= 9
UNION ALL
SELECT 'Other', COALESCE(SUM(num_added), 0), 10
FROM ranked
WHERE position > 9
ORDER BY position;
```

Ranking by count alone with `RANK()` could put ten organizations in the first nine places. [`ROW_NUMBER()`](https://duckdb.org/docs/stable/sql/functions/window_functions) gives each organization one position, with `org_id` breaking ties. If only eight organizations added users, the result has eight names plus a zero for “Other”.

A user joining two organizations in “Other” contributes twice to its total. Counting distinct people across those organizations would answer a different question.

</details>

### 2. Active users

> Count users with events on at least two distinct days during the last complete week.

<details>
<summary>Compare two events with two active days</summary>

```sql
WITH active AS (
    SELECT user_id
    FROM activity
    WHERE event_ts >= date_trunc('week', CURRENT_DATE) - INTERVAL '1 week'
      AND event_ts <  date_trunc('week', CURRENT_DATE)
      AND user_id IS NOT NULL
    GROUP BY user_id
    HAVING COUNT(DISTINCT CAST(event_ts AS DATE)) >= 2
)
SELECT COUNT(*) AS active_users
FROM active;
```

Five clicks on Tuesday count as one day. A Wednesday click qualifies that user even if it occurred in a different organization. Grouping first leaves exactly one row per qualifying user.

</details>

### 3. Enterprise champions

> Identify users active in more than one enterprise organization within a week of joining.

<details>
<summary>Compare definitions of the first week</summary>

Clarify whether the clock starts at account creation or separately for each membership. This answer counts seven days from the user's first addition to each organization. Two distinct active dates must fall inside each window.

```sql
WITH first_join AS (
    SELECT m.user_id, m.org_id, MIN(m.added_ts) AS joined_at
    FROM membership AS m
    JOIN organizations AS o ON o.org_id = m.org_id
    WHERE o.class = 'enterprise'
    GROUP BY m.user_id, m.org_id
), active_orgs AS (
    SELECT f.user_id, f.org_id
    FROM first_join AS f
    JOIN activity AS a
      ON a.user_id = f.user_id AND a.org_id = f.org_id
     AND a.event_ts >= f.joined_at
     AND a.event_ts <  f.joined_at + INTERVAL '7 days'
    GROUP BY f.user_id, f.org_id
    HAVING COUNT(DISTINCT CAST(a.event_ts AS DATE)) >= 2
)
SELECT user_id, COUNT(*) AS enterprise_orgs
FROM active_orgs
GROUP BY user_id
HAVING COUNT(*) >= 2;
```

A Tuesday 09:00 join excludes events at 08:59 and at exactly 09:00 the following Tuesday. Comparing timestamps before extracting dates keeps those events outside the window. Rejoining the same organization leaves the original start intact.

</details>

### 4. Weekly active users

> Count users in each category for each of the last 52 complete weeks. Use the definition of an active user from question 2.

| Category | Active two weeks ago | Active last week | Active this week |
| --- | --- | --- | --- |
| New | No | No | Yes |
| Active | Either | Yes | Yes |
| Snoozed | Either | Yes | No |
| Reactivated | Yes | No | Yes |

Here “new” includes a return after at least two inactive weeks. Identifying someone's first week ever would require their earlier history.

<details>
<summary>Compare weekly counts across gaps in activity</summary>

Read 54 weeks to classify the first of the 52 reported weeks. `LAG` locates the previous qualifying week for each user. A gap of exactly two weeks means one snooze followed by a reactivation.

```sql
WITH bounds AS (
    SELECT date_trunc('week', CURRENT_DATE) AS this_week
), active AS (
    SELECT user_id, date_trunc('week', event_ts) AS wk
    FROM activity CROSS JOIN bounds
    WHERE event_ts >= this_week - INTERVAL '54 weeks'
      AND event_ts < this_week AND user_id IS NOT NULL
    GROUP BY user_id, wk
    HAVING COUNT(DISTINCT CAST(event_ts AS DATE)) >= 2
), gaps AS (
    SELECT user_id, wk,
           LAG(wk) OVER (PARTITION BY user_id ORDER BY wk) AS prev_wk,
           LEAD(wk) OVER (PARTITION BY user_id ORDER BY wk) AS next_wk
    FROM active
), categories AS (
    SELECT wk, CASE
        WHEN prev_wk = wk - INTERVAL '1 week' THEN 'active'
        WHEN prev_wk = wk - INTERVAL '2 weeks' THEN 'reactivated'
        ELSE 'new' END AS category
    FROM gaps
    UNION ALL
    SELECT wk + INTERVAL '1 week', 'snoozed'
    FROM gaps
    WHERE next_wk IS NULL OR next_wk > wk + INTERVAL '1 week'
), calendar AS (
    SELECT wk
    FROM bounds, generate_series(this_week - INTERVAL '52 weeks',
                                 this_week - INTERVAL '1 week',
                                 INTERVAL '1 week') AS weeks(wk)
)
SELECT wk,
       COUNT(*) FILTER (WHERE category = 'new') AS new_users,
       COUNT(*) FILTER (WHERE category = 'active') AS active_users,
       COUNT(*) FILTER (WHERE category = 'snoozed') AS snoozed_users,
       COUNT(*) FILTER (WHERE category = 'reactivated') AS reactivated_users
FROM calendar LEFT JOIN categories USING (wk)
GROUP BY wk
ORDER BY wk;
```

The second half of `UNION ALL` adds one snooze for the first missed week. A user active in weeks 1 and 3 contributes a snooze in week 2. The calendar preserves weeks with zero users in all four categories.

</details>

### 5. Joint interview time

> Calculate how much time two interviewers spend together in the same room. Each interviewer tags in and out on their own schedule. At most two people fit (it's a small room).

Assume complete records and no overlapping visits by the same interviewer. Each row in `interview` records one uninterrupted visit.

| interviewer_id | start_time | stop_time |
| --- | --- | --- |
| A | 2024-02-01 09:00 | 2024-02-01 09:30 |
| B | 2024-02-01 09:10 | 2024-02-01 09:20 |
| C | 2024-02-01 09:20 | 2024-02-01 09:40 |

#### 5a. Total time using a self join

<details>
<summary>Compare overlap boundaries and the total in minutes</summary>

```sql
SELECT COALESCE(SUM(epoch(
    LEAST(a.stop_time, b.stop_time) - GREATEST(a.start_time, b.start_time)
)), 0) / 60 AS joint_minutes
FROM interview AS a
JOIN interview AS b
  ON a.interviewer_id < b.interviewer_id
 AND a.start_time < b.stop_time
 AND b.start_time < a.stop_time;
```

A shares ten minutes with B and ten more with C. The ID comparison counts each pair once, so the total is 20 minutes. [`epoch`](https://duckdb.org/docs/current/sql/functions/interval) converts each interval to seconds before adding the durations.

</details>

#### 5b. Time per pair

<details>
<summary>Compare the people who shared each interval</summary>

```sql
SELECT a.interviewer_id AS first_id, b.interviewer_id AS second_id,
       SUM(epoch(LEAST(a.stop_time, b.stop_time)
                 - GREATEST(a.start_time, b.start_time))) / 60 AS joint_minutes
FROM interview AS a
JOIN interview AS b
  ON a.interviewer_id < b.interviewer_id
 AND a.start_time < b.stop_time
 AND b.start_time < a.stop_time
GROUP BY first_id, second_id
ORDER BY first_id, second_id;
```

B leaves exactly when C enters at 09:20. Strict inequalities exclude that pair because they share zero minutes.

</details>

#### 5c. Total time using a window function

<details>
<summary>Compare the room count with the pair totals</summary>

```sql
WITH tags AS (
    SELECT start_time AS tag_time, 1 AS delta FROM interview
    UNION ALL
    SELECT stop_time, -1 FROM interview
), changes AS (
    SELECT tag_time, SUM(delta) AS change
    FROM tags
    GROUP BY tag_time
), intervals AS (
    SELECT tag_time, LEAD(tag_time) OVER (ORDER BY tag_time) AS next_time,
           SUM(change) OVER (ORDER BY tag_time) AS people
    FROM changes
)
SELECT COALESCE(SUM(epoch(next_time - tag_time)), 0) / 60 AS joint_minutes
FROM intervals
WHERE people = 2;
```

At 09:20 one departure and one arrival cancel. The room stays at two people until 09:30, yielding the same 20 minutes.

A naive self join can compare every pair of N visits, requiring O(N²) comparisons. Sorting 2N timestamps typically takes O(N log N) comparisons, but this window query loses the pair identities. Check the execution plan before promising a speedup.

</details>

## More practice from TJ Murphy

TJ Murphy calls this format “bring your own database”. Choose one SQL dialect you know well enough to explain. The interviewer describes the tables and can look up function names for you.

| Prompt | Task | Useful tools |
| --- | --- | --- |
| 1. Sports teams | Given team names and IDs, list the ten teams with the most wins in 2024. The matches table records the season, winner ID and loser ID. | Filter by season, join, group |
| 1.5. All others | Given the 2024 win count by team, return the top nine and a tenth row for all others. | CTE, subquery, union, anti join or self join |
| 2. Repeat customers | Count customers who purchased on at least two distinct dates. Multiple purchases on one day only count once. | Group, count distinct dates, aggregate |
| 3. Organic orders | Attribute each order to the customer's last marketing contact before purchase. Count buyers whose orders were all organic under this rule. | Time range join, window functions |

For question 3, specify how far back a touch can count. Agree on how to classify orders without any prior contact.

Murphy changes prompts at the same difficulty when a candidate gets stuck. Strong answers on 1 and 2 can be enough. Prepare `SELECT`, `FROM`, `WHERE`, joins, CTEs, `GROUP BY`, `HAVING`, `IN`, `NOT IN` and basic types. His screen gives little weight to data modification, indexes, temporary tables or performance tuning.

> “Silent and technically correct is a failure.” (TJ Murphy)

Explain your choices out loud, especially when several queries produce the same ten teams.

## Applied statistics with baseball

Adapted from [@PhDemetri's baseball question](https://twitter.com/PhDemetri/status/1673917856055001090), which attributes the 40% estimate to Bill James.

> A .275 hitter and a .300 hitter each get three at bats per game for 15 games. Estimate the chance that the .275 hitter gets strictly more hits. Use a normal approximation to estimate the probability without simulation.

Treat the 45 at bats per player as independent trials. Each player's batting average gives the hit probability on each trial.

<details>
<summary>Compare the approximation with and without a continuity correction</summary>

Let D equal hits by the .275 batter minus hits by the .300 batter. Independent counts have additive variances, even when subtracting one count from the other.

| Quantity | Calculation | Result |
| --- | --- | ---: |
| Mean difference | 45 × (0.275 − 0.300) | −1.125 |
| Variance | 45 × (0.275 × 0.725 + 0.300 × 0.700) | 18.421875 |
| Standard deviation | Square root of the variance | 4.292 |

A tie gives D = 0, while winning requires D ≥ 1. The continuity correction places the boundary halfway between those values.

```python
from statistics import NormalDist

difference = NormalDist(mu=-1.125, sigma=18.421875**0.5)
print(1 - difference.cdf(0.5))
```

The normal approximation with the continuity correction gives **35.25%**. Using zero as the boundary gives 39.66%, close to the original 40% estimate. Summing the exact binomial probabilities for a strict win gives 35.22%.

</details>

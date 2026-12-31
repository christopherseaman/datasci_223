# Week 02 teaching notes

## Why Memory Limits Sneak Up On Us

“The two requests use exactly the same readings. Which one could you email as a table in the message itself?”

## Polars Essentials

“Why five columns? The extract omits the facility, but somebody still has to decide which rows belong.”

## LIVE DEMO!

“The file is 5.66 MiB. How much space does the same data need after Python decodes it?”

“The score is absent from the two output columns. Where does the plan still need it?”

“Suppose the extract no longer fits in RAM. Which line can still write it to disk?”

## Counting, Grouping and Joining at Scale

### SQL interview practice

“One patient has two diabetes rows at North. How many times does that patient count at North?”

“Before writing SQL, tell me the grain of your answer. Does B count at both sites? What would you expect South’s row to say?”

“Now the director wants every clinic, including West, which sent us nothing. Which table should we start from? How is West different from South?”

### `group_by` + `agg` + `join`

“The patient count stayed at two. Where did the four extra heart rates come from? Which patient just got three votes per reading?”

### Build one row per bedtime date

“The watch kept recording past midnight. Which diary date should supply the key for 00:20?”

## LIVE DEMO!!

“The left join keeps 62 nights with no usable segments. What would an inner join tell Noor about those nights?”

## Building a Polars Pipeline

### Monthly facility summary

“Which three columns survived this time? We dropped patient ID because this average gives each reading one vote.”

### Release a configured report

“Can we call all 46 unpaired sensor nights missing diary values? First check those nights for missing SDNN.”

## LIVE DEMO!!!

“Ask the sensor team to investigate first. The report shows 62 nights without usable segments and 46 without diary efficiency.”

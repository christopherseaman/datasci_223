# Week 02 teaching notes

## Why Memory Limits Sneak Up On Us

“Two clinics, twelve months. I can fit the monthly summary in an email. What changes if someone asks for every reading behind it?”

## Polars Essentials

“Why five columns? The extract omits the facility, but somebody still has to decide which rows belong.”

## LIVE DEMO!

“The file is about 5.8 MiB. How much space does the same data need after Python decodes it?”

“The score is absent from the two output columns. Where does the plan still need it?”

“Suppose the extract no longer fits in RAM. Which line can still write it to disk?”

“The extract has a timestamp and heart rate. Without the device ID, how would you tell two participants apart?”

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

“Coverage fell by 55. Who spotted the two nights that gained coverage? There are 59 changed nights in all.”

## Building a Polars Pipeline

### Monthly facility summary

“Which three columns survived this time? We dropped patient ID because this average gives each reading one vote.”

### Release a configured report

“Can we call all 46 unpaired sensor nights missing diary values? First check those nights for missing SDNN.”

## LIVE DEMO!!!

“The feed stops before the final night ends. Leaving it out changes 62 versus 46 to 59 versus 44. The sensor team still gets the first call.”

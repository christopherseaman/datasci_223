# 01: Defensive Programming and Debugging

## Reproduce the intake

“Friday's report has ten people on it. Today's run stopped. Can someone open the same file in a fresh kernel? Read back the resolved path and age dtype. Which checks would still catch a bad row elsewhere in the file?”

## Decide which batches can feed the report

“The 159.6 on the screen is a computed result. Where did 500 kg enter the calculation? Which input gives a traceback, and which one goes straight through to the report?”

“What would you tell the source team about the batch? Give them the field that failed and how many rows the check found.”

“P001's rounded BMI is 29.2. If Maya sets the cutoff to 29.2, does P001 enter the count? Check the new total before putting the cutoff back.”

“Maya can share the cutoff with another analyst. If a script uses a token to retrieve the file, how can we share the run instructions with the token left out?”

## Trace the missing follow-up list

“P004 is 71 on the form. Which value does the debugger show just before the comparison? If we change `>` to `>=`, who else appears? Look up P038.”

“Two reports can both say ten. If one duplicates a patient and drops another, the count stays ten. Which output would show the difference?”

“Ruff underlines the misspelled name. The formula has no underline. Watch both calculations for the same input and compare them with the expected BMI.”

## Verify Maya's lab follow-up queue

“The lab fixture has a 99, a 100, and a 126. Check these patients before looking at the top of the queue. A score can be correct for a patient who should have stayed out.”

# Week 03 teaching notes

## SQL in notebooks (JupySQL + DuckDB/SQLite)

“InvoiceId appears in both tables. Which table lets us add each invoice total once?”

## SQL basics

“Patient A has two results. Patient B has a lab order with no result. We counted two patients and two measurements. Who supplied those measurements?”

## LIVE DEMO!

“Check the `pk` marker on `InvoiceId`. Sweden and the minimum price leave invoices 87, 271 and 326. Which filter belongs in Nina’s store total? Neither. All 412 invoices contribute.”

## Joins: combine tables safely

“A $10 invoice has two items, one for $4 and one for $6. The join prints $10 on each line. Which columns add up to $10?”

## LIVE DEMO!!

“The inner query returns invoice IDs 326 and 401 after grouping by country. Which counts should change when 412 invoices become 2,240 lines? Which total should still read $2,328.60 after the catalog joins?”

## Window functions

“Two genres in Argentina earned $8.91 each. We need to sort them alphabetically for display. What happens if we use alphabetical order inside the revenue rank too?”

## LIVE DEMO!!!

“Both Alternative & Punk and Rock have rank one. Which survives `list_order = 1`? Alphabetical order picks Alternative & Punk. The sales figures alone give us a tie.”

“In the mystery, each clue needs a key that connects the evidence to the next query. Is a first name enough to identify one person?”

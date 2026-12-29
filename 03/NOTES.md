# Week 03 teaching notes

## Find the table that answers the question

Point to InvoiceId in both tables. Ask which table lets you add each invoice total once.

## LIVE DEMO!

Have students find the `pk` marker on `InvoiceId`. When both filters apply, the preview shows invoices 87, 271, and 326. Nina's store total uses all 412 invoices.

## Join sales lines and reconcile the total

On the two-line example, have someone say the duplicated total out loud. Then compute the two line values and add them.

## LIVE DEMO!!

Have students run the inner query first. It returns IDs 326 and 401 when grouped by country. Before the full audit, ask which counts change from invoices to lines and which totals should stay fixed after the joins.

## Rank genres within each market

Use Argentina to distinguish rank from display order. The two tied genres have the same revenue. Only one comes first alphabetically.

## LIVE DEMO!!!

Have students identify the Argentina tie from the grouped rows before showing the rank. Ask which of the two rank-one rows survives `list_order = 1` and why. In the mystery, each checkpoint needs a key that connects the evidence to the next query.

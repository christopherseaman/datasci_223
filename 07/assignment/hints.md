# Assignment 7 hints

Fit the vectorizer once per corpus and use its transform method for the query. When both methods return a matrix, inspect which dimension corresponds to the tickets. Filter zero scores before taking the top three.

For the model reply, start with the result you would return on review. Check the type, keys, and source ID before trusting fields. Handle the two nulls before checking the evidence sentence. Split on periods, trim spaces, and compare only sentences that ended with a period.

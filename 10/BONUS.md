# More experiment designs and ways to improve precision

Dr. Demetri Pananos’s [guest slides](media/ab_testing_lecture.pdf) develop the original subscription experiment. The [earlier statistical test chart](https://github.com/christopherseaman/datasci_223/blob/main/refs/lectures_24/10/statistical-tests.pdf) branches on variable types, group counts, and independent or paired samples. Use it after writing down the independent unit and the quantity the study should estimate.

## Power and detectable changes

At a 30% baseline, comparing 30% with 35% in independent, equally sized groups gives about 1,375 people per arm using a normal approximation with two-sided alpha .05 and 80% power. Smaller effects need more observations. Recruiting by clinic can reduce effective sample size because observations within clinics tend to resemble each other.

## Looking more than once

A fixed-horizon interval assumes the stopping rule used to build it. Always-valid confidence sequences or prespecified group-sequential boundaries allow specified interim decisions; the price is generally a wider interval or stricter early boundary. Quality checks on event delivery serve a different purpose and should continue throughout collection.

## CUPED

Returning users may have pre-experiment engagement that predicts the new outcome. Regress the outcome on the baseline covariate and subtract the predicted contribution of its deviation from the baseline mean. Compare the randomized arms on the adjusted scale. A strong pre-period association reduces noise, while a measurement affected by the treatment can distort the comparison.

## A different outcome changes the analysis

For paired binary outcomes, count pairs that switch in each direction. McNemar’s test uses these discordant pairs. For several independent groups with a numeric outcome, consider an omnibus comparison and plan the contrasts that answer the research question. For a case-control sample, the odds ratio is often estimable even when population risks are unavailable. Neither a statistical test nor adjustment by itself establishes exchangeability in an observational design.

# Preregistration: The lifters we never see again: dropout and the measured progress of competitive powerlifters

Version 1.0. This plan was written before the locked data were opened. The date that counts is the date of the public release that contains this file, as recorded by Zenodo. Later changes appear as new versions, with the reason stated, and never replace this one.

## Metadata

### Description

Studies of strength can follow only the athletes who keep competing. In a public powerlifting archive, two of three results have no follow-up about a year later. We test whether the usual correction for such dropout survives a check based on lifters who missed the window but came back later. The hypotheses come from a random 30% of lifters. The other 70% have not been analysed and are used for the test.

### Contributors

Juhani Merilehto; Samuli Oja

### License

CC-BY 4.0

### Subject

Kinesiology; Sports Sciences; Applied Statistics

### Tags

powerlifting; strength; dropout; survivorship bias; missing data; tabular foundation model; open data

## Study information

### Research questions

1.  Do lifters who miss a year and return later gain less than their earlier record predicts?

2.  Does the usual correction for dropout still raise the average yearly change once this shortfall is taken into account?

3.  Does a tabular foundation model (TabICLv2) improve the correction?

### Hypotheses

- H1 (directional, primary): late returners gain less per year than lifters with a similar record who did not miss the window.

- H2 (directional, secondary): the same-record correction raises the average yearly change, but once missing lifters are assumed to fall short as late returners did, the average is less than 0.5 points above the usual one.

- H3 (method): TabICLv2 predicts who returns less well than gradient boosting (higher log loss), yet its same-record estimate differs by less than 0.3 points.

## Data description

### Datasets used

OpenPowerlifting, export of 19 December 2026 (revision ff7206c5; 4,100,791 entries). We use full meets (squat, bench press and deadlift) in raw equipment with a positive total and body weight.

### Data availability

Publicly available

### Data access

No restrictions. The maintainers place the data in the public domain. The download link always gives the newest export, so the file used is identified by checksum: SHA-256 of the CSV 6e85342577b39ab55f0bf732592428185a59d7d67d00b6f481795c2232d42259.

### Data identifiers

<https://www.openpowerlifting.org>

### Access date

December 2026 (export dated 19 December 2026)

### Data collection procedures

Volunteers collect published meet results from federations worldwide. Coverage varies by country, federation and year. The sample is competitive lifters, not the public.

### Data collection procedures documentation

<https://gitlab.com/openpowerlifting/opl-data>

### Codebook

<https://openpowerlifting.gitlab.io/opl-csv/bulk-csv-docs.html>. Fields used: Name, Sex, Event, Equipment, Age, BodyweightKg, all nine attempts, TotalKg, Place, Date, MeetCountry, Federation, ParentFederation, Tested.

## Variables

### Manipulated variables

Not applicable. This is an observational study.

### Measured variables

- **Index meet:** a lifter’s last raw full meet in a calendar year, from January 2012 to 14 September 2018.

- **Seen:** another raw full meet 9 to 18 months later. If there are several, the one closest to a year counts.

- **Outcome:** 100 × the change in the natural log of the total, per year. This is close to % a year.

- **Late returner:** not seen, but with a raw full meet 18 to 36 months after the index meet. Used for index meets up to 14 March 2017.

- **Covariates, 17:** sex, age, body weight, year, years since debut, number of earlier meets, days since the last one, meets that year, log total, total relative to body weight and sex, last change, whether there was one, share of attempts made, placing, and whether the meet was drug-tested, IPF-affiliated or in the USA.

### Missing data

Missing outcomes are the subject of the study. Index meets without a recorded age are left out. A missing last change is set to 0 and flagged.

### Unit of analysis

Index meets, with uncertainty calculated by lifter. A fixed hash of the name assigns 30% of lifters to exploration. That sample held 45,579 index meets from 29,529 lifters, so the locked 70% should hold about 106,000 from 69,000.

### Statistical outliers

The yearly change is limited to ±40. No record is removed.

### Sampling weights

None exist and none are used.

## Knowledge of data

### Prior publication or dissemination

None published by us. Exploratory technical reports on this and other questions in the same archive are drafted. Latella et al. (2023, doi 10.1007/s40279-023-01962-6) modelled strength over time in lifters with at least three competitions and found no sign of survivorship bias.

### Prior knowledge

Both authors know all results from the exploration sample. There, the usual yearly change was 5.5%, the same-record answer 6.6% and the late-returner answer 5.4%. Late returners fell short by 1.8 points a year (1.5 to 2.1).

Some facts are known about the whole archive, locked lifters included. Of 305,725 raw lifters who debuted before 2024, 141,357 have one recorded meet. Our study “The forced break” used all regular lifters from before 2020. It gives their average change over 18 to 36 months, the yearly trend in it, and return rates of about 42%. For its 2020 cohort, it is also known who competed again and when.

No comparison of late returners with other lifters, and no correction for dropout, has been made in the locked lifters. The analysis script refuses to open them without the link of this registration.

H3 was reversed after exploration. An earlier draft expected TabICLv2 to predict returns better than regression, and it did worse. Its log loss also depends on the order of the training rows: 0.600 to 0.677 over seven orders, against 0.594 for boosting.

## Analyses

### Statistical models

**Same-record answer.** A doubly robust mean: a model for the chance of being seen and a model for the yearly change are fitted on one half of the lifters and applied to the other. The main method is gradient boosting (scikit-learn: 150 iterations, learning rate 0.05, 15 leaves, at least 40 records per leaf, seed 0). Chances are limited to 0.02 to 0.98.

**H1.** Among lifters who competed 18 to 36 months after the index meet, the yearly change to that meet and the indicator of a missed window are both adjusted for the record and the time span (boosting, five folds). The shortfall is the slope between what is left of the two.

**H2.** The late-returner answer is the same-record answer plus the shortfall times the share of lifters not seen. It is compared with the average of lifters who were seen.

**H3.** TabICLv2 (tabicl 2.2.1, default settings, at most 25,000 training rows per fit, drawn in random order with a fixed seed) replaces boosting in the same-record answer.

All intervals are clustered by lifter. All settings are fixed in src/confirm.py in this repository.

### Effect size

A shift of 0.5 points in the average yearly change is the smallest that matters. It is about a tenth of the usual average.

### Statistical power

Precision is scaled from the exploration sample to one 7/3 as large. The expected half-widths are 0.2 points for H1 and 0.1 for H2. With 80% power, we would detect a shortfall of 0.3 points. The exploratory shortfall was 1.8.

### Inference criteria

Two-sided 95% intervals, all ages together.

| Result                                                                                                                     | What the paper will say                                     |
|----------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------|
| Shortfall: interval wholly below 0                                                                                         | H1 supported; the same-record assumption fails              |
| Same-record answer above the usual one, and late-returner answer less than 0.5 points above it, both by the whole interval | H2 supported; the raised average does not survive the check |
| Late-returner answer above the usual one, interval excludes 0                                                              | Dropout hides improvement                                   |
| Late-returner answer below the usual one, interval excludes 0                                                              | Dropout hides decline                                       |
| That interval includes 0                                                                                                   | The data cannot tell which way dropout distorts the average |

H3 is supported if the difference in log loss has an interval wholly above 0 and the two estimates lie within 0.3 points. H1 is the only primary test, so no correction for multiple tests is made.

### Assumption violation or model non-convergence

We do not assume that the record explains dropout, since this is what H1 tests. Neither corrected answer is presented as a bound. If TabICLv2 cannot be run, H3 is reported as not tested. Any other departure from the code is listed in the paper with its reason.

### Reliability and robustness testing

- **Replication after the pandemic:** the same script repeats H1 and H2 for index meets from January 2022 to 14 June 2025 in the same locked lifters, with late returners from index meets up to 14 December 2023. This is reported beside the main result and does not change its verdict. Results of the last months before the export may be incomplete.

- **Other models:** regression with splines and TabICLv2 are reported whatever they show.

- **Age bands:** under 23, 23 to 34, 35 to 49, and 50 and over, descriptive only.

- **Known-answer test, done:** both corrections were unbiased when the record explained dropout. With hidden slumps, the same-record answer was 2.7 points too high and the late-returner answer 1.4, in 200 simulated datasets of 12,000 lifters.

The complete script has been run on the exploration sample and gives the results of the report, apart from small changes for TabICLv2 because of the row order.

### Exploratory analysis

Results for lifters with two or more years in the sport, by sex and by country may be shown. They are labelled exploratory. A shortfall may come before the break or because of it, and the study cannot say which.

# Ranker file format

`ranker.bin` holds the gradient-boosted trees that LightGBM trained, in a flat layout
the Java service scores from directly. All integers and floats are little-endian.

## Header

| Offset | Type | Field |
| --- | --- | --- |
| 0 | 8 bytes | magic, ASCII `ENCRNK01` |
| 8 | u32 | number of features, `F` |
| 12 | u32 | number of trees |
| 16 | | `F` feature names, each a u16 length followed by that many UTF-8 bytes |

The service refuses a file whose feature names differ, in name or order, from the
features it computes.

## Trees

The trees follow one after another. Each tree with `N` inner nodes is:

| Type | Field |
| --- | --- |
| u32 | `N`; zero for a tree that is a single leaf |
| i32 x N | feature tested at each inner node |
| f64 x N | threshold of each inner node |
| i32 x N | left child of each inner node |
| i32 x N | right child of each inner node |
| f64 x (N + 1) | leaf values |

A child that is zero or more is another inner node of the same tree, and always one
with a higher number than its parent. A negative child `c` is leaf number `~c`
(that is, `-c - 1`). This is LightGBM's own numbering.

## Scoring

For each tree, start at inner node 0 and go left when the feature's value is at most
the threshold, otherwise right, until a leaf is reached. A candidate's score is the
sum of its leaf values over all trees, added in file order. A higher score ranks earlier.

Features are 32-bit floats widened to 64 bits before the comparison; thresholds, leaf
values and the sum are 64-bit. These are the steps LightGBM takes, so the Java scores
equal LightGBM's exactly. The ranker is trained with `use_missing=False`, and a
missing value (NaN) is read as zero, as LightGBM does for such a model.

## `ranker_scores.bin`

Written beside `ranker.bin`: LightGBM's scores for the first 20,000 rows of the
feature log, as f64 values with no header. `RankerReport` scores the same rows in Java
and fails if any score differs.

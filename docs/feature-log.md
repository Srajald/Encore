# Feature log format

`artifacts/features.bin` is the ranker's training data. The Java service writes it
while it replays the days before the test gap; Python reads it to train the ranker.
All integers and floats are little-endian.

## Header

| Offset | Type | Field |
| --- | --- | --- |
| 0 | 8 bytes | magic, ASCII `ENCFLG01` |
| 8 | u32 | header size in bytes; the first row starts here |
| 12 | u32 | number of features per row, `F` |
| 16 | u64 | number of rows; written when the log is closed |
| 24 | u32 | gap in seconds between the newest event a request could see and the request |
| 28 | u32 | label window in seconds |
| 32 | u32 | the most candidates any request has |
| 36 | u32 | reserved, zero |
| 40 | | `F` feature names, each a u16 length followed by that many UTF-8 bytes |

A file whose size does not equal the header size plus rows times row size was not
closed properly, and both readers refuse it.

## Row (16 + 4 x F bytes)

One row per candidate track offered to one listener.

| Offset | Type | Field |
| --- | --- | --- |
| 0 | u32 | request number, counting from zero |
| 4 | u32 | listener id |
| 8 | u32 | request time in seconds |
| 12 | u32 | candidate track id |
| 16 | f32 x F | features, in the order the header names them |

Rows of one request are consecutive and in retrieval order, best first. Requests of
one day share a request time and are in ascending listener order.

## Labels

The log holds no labels. A candidate's label is whether its listener played the track
(at least half of it) from the request time up to, but not including, the request time
plus the label window. The trainer joins that from the event file.

## Features

`CandidateFeatures.java` is the only code that computes them; the log and the serving
path both call it. Each value describes the moment of the request.

| Name | Meaning |
| --- | --- |
| `retrieval_score` | dot product of the listener's taste vector and the track vector |
| `retrieval_rank` | position in the retrieval result, 0 for the best |
| `retrieval_score_gap` | best retrieval score in the result minus this one |
| `listener_plays` | all plays by the listener |
| `listener_recent_plays` | plays in the listener's recent window (at most 200) |
| `listener_idle_seconds` | time since the listener's latest play |
| `track_plays` | all plays of the track by anyone |
| `track_recent_plays` | times the listener played this track within their recent window |
| `track_last_played_seconds` | time since the listener last played it, or -1 if not in the window |
| `artist_plays` | the listener's plays of this track's artist |
| `artist_share` | the same as a share of all the listener's plays |
| `track_popularity_1h` | play count of the track where a play loses 10% of its weight per hour |
| `track_popularity_24h` | the same with 10% lost per 24 hours |

"Plays" are positive listens throughout: at least half the track was played.

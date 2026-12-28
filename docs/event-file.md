# Event file format

`data/events.bin` holds every event in one file that both Python and Java read.
All integers are little-endian.

## Header (32 bytes)

| Offset | Type | Field |
| --- | --- | --- |
| 0 | 8 bytes | magic, ASCII `ENCEVT01` |
| 8 | u32 | record size in bytes (16) |
| 12 | u64 | number of records |
| 20 | u32 | smallest timestamp |
| 24 | u32 | largest timestamp |
| 28 | u32 | reserved, zero |

## Record (16 bytes)

| Offset | Type | Field |
| --- | --- | --- |
| 0 | u32 | timestamp in seconds, 5-second resolution |
| 4 | u32 | listener id |
| 8 | u32 | track id |
| 12 | u16 | track length in seconds, capped at 65535; 0 for non-listens |
| 14 | u8 | percent of the track played, 1 to 100; 0 for non-listens |
| 15 | u8 | flags: low 7 bits are the event type, high bit is set for organic events |

Event types: 0 listen, 1 like, 2 dislike, 3 unlike, 4 undislike.

## Order

Records are sorted by timestamp, then listener id, then event type, then their
row in the source file. Timestamps repeat often, so this tie rule is what makes
two conversions of the same data byte-identical and every replay repeatable.

## Companion file: track artists

`data/track_artists.bin` tells the feature store which artist each track belongs to.

| Offset | Type | Field |
| --- | --- | --- |
| 0 | 8 bytes | magic, ASCII `ENCMAP01` |
| 8 | u32 | number of tracks, `count` |
| 12 | u32 | reserved, zero |
| 16 | u32 x count | track ids, ascending |
| 16 + 4 x count | u32 x count | artist id of each track, in the same order |

A track with several artists keeps the first one listed in the dataset.

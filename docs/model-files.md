# Model files

Phase 2 exports two files that the Java service loads at start-up.

## `track_vectors.bin`

All integers and floats are little-endian.

| Offset | Type | Field |
| --- | --- | --- |
| 0 | 8 bytes | magic, ASCII `ENCVEC01` |
| 8 | u32 | number of tracks, `count` |
| 12 | u32 | vector length, `dim` |
| 16 | u32 x count | track ids, ascending |
| 16 + 4 x count | f32 x count x dim | vectors, one row per track, in the same order |

## `user_encoder.onnx`

| | Name | Type | Shape |
| --- | --- | --- | --- |
| Input | `history` | int64 | [batch, length] |
| Output | `taste` | float32 | [batch, dim] |

`history` holds a listener's most recent plays, oldest first, left-padded with
zeros to exactly `length` entries. Each entry is a track index: the track's row
in `track_vectors.bin` plus one. Zero is padding, and a track that has no row is
left out of the history.

A track's score for the listener is the dot product of `taste` with the track's
vector. Higher is better.

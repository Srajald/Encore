"""Evaluation constants, matching the Yambda benchmark code. Times are in seconds."""

HOUR = 60 * 60
DAY = 24 * HOUR

GAP = HOUR // 2
VAL_SIZE = DAY
TEST_SIZE = DAY
LAST_TIMESTAMP = 26_000_000
TEST_TIMESTAMP = LAST_TIMESTAMP - TEST_SIZE

# A listen is positive when at least this percent of the track was played.
LISTEN_THRESHOLD = 50

KS = (10, 100)

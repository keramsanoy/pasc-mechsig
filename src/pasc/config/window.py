"""Time limit shared by the cohort helpers and the feature extraction."""

# No clinical feature uses a record later than this many days after the index date.
# A case needs a first PASC diagnosis at day 90 or later.
FEATURE_MAX_DAY = 90

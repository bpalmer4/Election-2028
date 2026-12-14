"""Constants shared by more than one module."""

RFOOTER = "marktheballot.blogspot.com"

# --- poll date columns
FIRST_DATE = "First Date"
MIDDLE_DATE = "Mean Date"
LAST_DATE = "Last Date"
ALL_DATES = [FIRST_DATE, MIDDLE_DATE, LAST_DATE]  # a list, not a tuple: pandas indexing expects one

# --- party colours
COLOR_COALITION = "royalblue"
COLOR_LABOR = "indianred"

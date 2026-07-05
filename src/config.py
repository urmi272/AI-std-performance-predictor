"""
Single source of truth for feature schema.

Both training (model_training.py) and inference (app.py) import from here,
so the web form, the preprocessing pipeline, and the trained model can never
drift out of sync with each other.
"""

TARGET = "G3"

# Numeric features and a sensible min/max/default for building HTML inputs
NUMERIC_FEATURES = {
    "age":        {"label": "Age",                         "min": 15, "max": 22, "default": 17},
    "Medu":       {"label": "Mother's Education (0-4)",    "min": 0,  "max": 4,  "default": 2},
    "Fedu":       {"label": "Father's Education (0-4)",    "min": 0,  "max": 4,  "default": 2},
    "traveltime": {"label": "Home-to-School Travel Time",  "min": 1,  "max": 4,  "default": 1},
    "studytime":  {"label": "Weekly Study Time",           "min": 1,  "max": 4,  "default": 2},
    "failures":   {"label": "Past Class Failures",         "min": 0,  "max": 4,  "default": 0},
    "famrel":     {"label": "Family Relationship Quality (1-5)", "min": 1, "max": 5, "default": 4},
    "freetime":   {"label": "Free Time After School (1-5)","min": 1,  "max": 5,  "default": 3},
    "goout":      {"label": "Going Out With Friends (1-5)","min": 1,  "max": 5,  "default": 3},
    "Dalc":       {"label": "Workday Alcohol Use (1-5)",   "min": 1,  "max": 5,  "default": 1},
    "Walc":       {"label": "Weekend Alcohol Use (1-5)",   "min": 1,  "max": 5,  "default": 1},
    "health":     {"label": "Current Health (1-5)",        "min": 1,  "max": 5,  "default": 3},
    "absences":   {"label": "School Absences",             "min": 0,  "max": 93, "default": 4},
    "G1":         {"label": "1st Period Grade (0-20)",     "min": 0,  "max": 20, "default": 10},
    "G2":         {"label": "2nd Period Grade (0-20)",     "min": 0,  "max": 20, "default": 10},
}

# Categorical features and their allowed values, used both for OneHotEncoder
# and for rendering <select> dropdowns in the form.
CATEGORICAL_FEATURES = {
    "school":     {"label": "School",                  "options": ["GP", "MS"]},
    "sex":        {"label": "Sex",                      "options": ["F", "M"]},
    "address":    {"label": "Home Address Type",        "options": ["U", "R"]},
    "famsize":    {"label": "Family Size",              "options": ["LE3", "GT3"]},
    "Pstatus":    {"label": "Parent's Cohabitation Status", "options": ["T", "A"]},
    "Mjob":       {"label": "Mother's Job",             "options": ["at_home", "health", "other", "services", "teacher"]},
    "Fjob":       {"label": "Father's Job",             "options": ["at_home", "health", "other", "services", "teacher"]},
    "reason":     {"label": "Reason for Choosing School", "options": ["course", "other", "home", "reputation"]},
    "guardian":   {"label": "Guardian",                 "options": ["mother", "father", "other"]},
    "schoolsup":  {"label": "Extra School Support",     "options": ["yes", "no"]},
    "famsup":     {"label": "Family Educational Support", "options": ["yes", "no"]},
    "paid":       {"label": "Extra Paid Classes",       "options": ["yes", "no"]},
    "activities": {"label": "Extra-Curricular Activities", "options": ["yes", "no"]},
    "nursery":    {"label": "Attended Nursery School",  "options": ["yes", "no"]},
    "higher":     {"label": "Wants Higher Education",   "options": ["yes", "no"]},
    "internet":   {"label": "Internet Access at Home",  "options": ["yes", "no"]},
    "romantic":   {"label": "In a Romantic Relationship", "options": ["yes", "no"]},
}

ALL_FEATURES = list(NUMERIC_FEATURES.keys()) + list(CATEGORICAL_FEATURES.keys())

# G1/G2 (prior period grades) are extremely predictive of G3 and represent
# "data leakage" for an early-warning use case (by the time you have G2,
# the term is basically over). We train both a full model and a
# leakage-free "early warning" model so the README / UI can be honest
# about this tradeoff.
LEAKAGE_FEATURES = ["G1", "G2"]

# Groups fields into "folder tabs" for the web form UI.
FORM_SECTIONS = [
    {
        "id": "academics",
        "label": "Academics",
        "fields": ["studytime", "failures", "absences", "G1", "G2"],
    },
    {
        "id": "lifestyle",
        "label": "Lifestyle & Habits",
        "fields": ["freetime", "goout", "Dalc", "Walc", "health", "activities", "romantic"],
    },
    {
        "id": "family",
        "label": "Family & Home",
        "fields": ["age", "sex", "address", "famsize", "Pstatus", "Medu", "Fedu",
                   "Mjob", "Fjob", "guardian", "famrel", "famsup", "internet", "nursery"],
    },
    {
        "id": "school",
        "label": "School Info",
        "fields": ["school", "reason", "traveltime", "schoolsup", "paid", "higher"],
    },
]


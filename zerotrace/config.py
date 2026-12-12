"""Constants shared by every script."""

TARGET, CATEGORY, ID = "label", "attack_cat", "id"
CATEG = ("proto", "service", "state")

# Official partition sizes per class: (train, test). load_data() asserts these.
EXPECTED = {
    "Normal": (56000, 37000), "Generic": (40000, 18871), "Exploits": (33393, 11132),
    "Fuzzers": (18184, 6062), "DoS": (12264, 4089), "Reconnaissance": (10491, 3496),
    "Analysis": (2000, 677), "Backdoor": (1746, 583), "Shellcode": (1133, 378), "Worms": (130, 44),
}
CATEGORIES = [c for c in EXPECTED if c != "Normal"]   # the nine attack categories, largest first
MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]

# Ten seeds fixed before the final run: 42 (primary), 7 and 21 (PR02 repeats), then 1-6 and 8.
SEEDS = [42, 7, 21, 1, 2, 3, 4, 5, 6, 8]
PRIMARY_SEED = 42

# TTL-derived fields (testbed artefacts) removed in the shortcut ablation.
TTL_FEATURES = ("sttl", "dttl", "ct_state_ttl")

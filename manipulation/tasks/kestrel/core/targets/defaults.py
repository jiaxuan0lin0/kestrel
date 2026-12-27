"""Target sets for new runs. Frozen experiments select their own set explicitly."""
from ..data_root import DATASETS

# The dataset the published sets are built from (tools only; training reads the data directory's objects and tables).
BASIC_ROOT = DATASETS / "h22_basic_dexonomy4000_20261220"
BASIC_TARGET_SET = "h22_basic"
BASIC_REST_TARGET_SET = BASIC_TARGET_SET + "_restmodes"
KESTREL_TARGET_SET = BASIC_REST_TARGET_SET
# A few grasps of the default set in one folder with all their inputs (scripts/kestrel/targets/build_example_set.py),
# a separate small part of the data (train/fetch_data.py --example).
EXAMPLE_TARGET_SET = "example"
# All subsets use the same observation scale. The largest distance of a target palm from its object's surface centroid is 0.318 m,
# 0.327 m with the origin's largest offset; the scale leaves room for larger objects.
BASIC_TARGET_POSITION_INPUT_SCALE_M = 0.50
# The digests of the published sets.
BASIC_DIGESTS = {
    BASIC_TARGET_SET: "afa6b50155a7bfb26f58b25faf71bde4fe37e2ff052e41b013b4d26c5095cf78",
    BASIC_REST_TARGET_SET: "57aaaa551a0f550fe0c7e6f3a31109859c28fe376b5e8a5d3202282aa66cc75a",
    EXAMPLE_TARGET_SET: "4622c885f73cce5fb14138095a0935091a123f564f42c2ffa494933f18d33854",
}
KESTREL_ARTIFACTS = {
    "settled_pose_bank_path": "derived_input/settled_pose_bank",
    "arm_start_table_path": "derived_input/arm_start_columns",
    "arm_grasp_height_table_path": "derived_input/arm_grasp_height_columns",
}
BASIC_HAND_TABLES = {
    "hand_tip_way_table_path": "hand_tip_way_table.npz",
    # The whole-hand rope field's directory (HAND_ROPE_FIELD_FILES; task/guidance/hand_rope.py).
    "hand_rope_field_path": "hand_rope_field",
}
# The ladder rows of the near starts (newton_producers/near_start_rows.py), a parameter of the scene reset.
NEAR_START_ROWS_PARAMETER, NEAR_START_ROWS_FILE = "near_start_row_table_path", "near_start_rows.npz"
HAND_ROPE_FIELD_FILES = {"field": "field.ts", "lookup": "lookup.pt", "checks": "checks.json"}

# The base environment configuration's target set (measured contacts of the floating hand); the reference tables' tests
# and builders default to it.
DEFAULT_TARGET_SET = "h22_s011_contact"

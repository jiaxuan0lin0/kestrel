"""Frozen object-shape inputs of the policy: the table of the frozen encoder's object codes in many frames (policy_table.py)
and the hand keypoints in the USD hand's link frames (keypoints.py).

The encoder itself is not part of this package: it is trained and applied offline (train/shape_encoder: run.sh trains it,
encode_orientations.py writes the table); a new object is encoded there, outside the training environment, and the
environment only reads the table.
"""

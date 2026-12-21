"""Official rules that an organizer's action can break, shared by the games
that follow them."""

from ...interface import IntegrityRule

MTR_NO_REPLACEMENT_AFTER_CUT = IntegrityRule(
    "MTR 2.10",
    "If a player drops from a tournament after a cut has been made, "
    "no other player is advanced as a replacement.",
)

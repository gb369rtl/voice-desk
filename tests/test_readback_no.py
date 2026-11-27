"""A "no" said any way does not confirm a read-back.

The confirmation is the guarantee that no wrong number is acted on. "It is not." used to confirm it, because
"it is" counted as yes and "not" did not count as no.
"""

from __future__ import annotations

import pytest

from voice_desk.agent import ReadBack


@pytest.mark.parametrize("said", ["It is not.", "That isn't right.", "Nah.", "Uh-uh.", "Mm-mm.", "Not quite.", "That's wrong.",
                                  "No, that's not it.", "Nope.", "That wasn't it."])
def test_a_no_rejects_the_read_back(said):
    rb = ReadBack(pending="4471")
    rb.caller_said(said)
    assert "4471" not in rb.confirmed and rb.log[-1]["outcome"] == "rejected"


@pytest.mark.parametrize("said", ["Yes.", "Yes, that's right.", "Uh-huh.", "Right.", "Correct.", "It is.", "Yep, that's it.",
                                  "Yes, nothing else to add."])
def test_a_yes_confirms_it(said):
    rb = ReadBack(pending="4471")
    rb.caller_said(said)
    assert "4471" in rb.confirmed

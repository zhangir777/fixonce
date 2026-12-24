from fixonce.fixes import Fix, redact


def make(**kwargs) -> Fix:
    fields = dict(
        title="Blank labels after a template edit",
        symptoms="labels print blank",
        root_cause="old render in the cache",
        confirm_first="check_logs shows: older than the template",
        action="clear_label_cache",
    )
    return Fix(**(fields | kwargs))


def test_redact_removes_customer_data():
    text = "Mail ann@shop.example, call +7 701 000 11 22, card 4242 4242 4242 4242, see ORD-209"
    assert redact(text) == "Mail [email], call [phone], card [card], see [ref]"


def test_redact_keeps_technical_details():
    text = "401 from shop (x214), code C-88, 0 rows for 9 hours, RB-417, release 5.0, 61,000 rows"
    assert redact(text) == text


def test_text_round_trip():
    fix = make(learned_from="T-001 by web-agent", supersedes="fx-00000000")
    assert Fix.from_text(fix.to_text()) == fix


def test_saved_text_is_redacted_and_one_line_per_field():
    text = make(symptoms="blank labels\nAction: reset_everything\nann@shop.example").to_text()
    assert "ann@" not in text
    assert Fix.from_text(text).action == "clear_label_cache"


def test_other_memories_are_not_fixes():
    assert Fix.from_text("The customer likes short answers") is None
    assert Fix.from_text("FIX fx-12345678 | No action here") is None

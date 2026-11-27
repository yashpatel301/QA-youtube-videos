from tubeqa.discover import _pick_track


def test_pick_track_prefers_wanted_language_and_manual():
    tracks = [{"code": "es", "generated": False}, {"code": "en", "generated": True}, {"code": "en-GB", "generated": False}]
    assert _pick_track(tracks, "en") == ("en", True)
    assert _pick_track(tracks, "es") == ("es", True)


def test_pick_track_falls_back_and_skips_unsupported():
    assert _pick_track([{"code": "fr", "generated": True}], "en") == ("fr", False)
    assert _pick_track([{"code": "ja", "generated": False}], "en") == (None, False)
    assert _pick_track([], "en") == (None, False)

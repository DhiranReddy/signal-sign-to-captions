"""The browser's model URLs must change whenever a model file changes (they are cached immutable)."""

from tools.export_web_assets import MODEL_VERSION_FILES, MODEL_VERSION_RE, model_version


def test_model_version_matches_exported_models():
    expected = model_version()
    for path in MODEL_VERSION_FILES:
        found = MODEL_VERSION_RE.search(path.read_text(encoding="utf-8"))
        assert found and found.group(1) == expected, (
            f"{path.name} has MODEL_VERSION {found and found.group(1)!r}, models hash to "
            f"{expected!r}: run python tools/export_web_assets.py"
        )

"""
Tests for the recipe transformer script.

These tests cover utility functions and parsing logic.
API calls are mocked to avoid actual OpenAI charges during testing.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# Add scripts directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from transform_recipes import (
    IMAGE_EXTENSIONS,
    MARKDOWN_EXTENSIONS,
    PDF_EXTENSIONS,
    extract_recipe_name,
    get_raw_recipes,
    load_manifest,
    save_manifest,
    slugify,
    strip_markdown_fences,
)


class TestSlugify:
    """Tests for the slugify function."""

    def test_basic_slugify(self):
        assert slugify("African Curried Soup") == "african-curried-soup"

    def test_slugify_with_special_characters(self):
        assert slugify("Mom's Famous Recipe!") == "moms-famous-recipe"

    def test_slugify_with_numbers(self):
        assert slugify("30-Minute Chicken") == "30-minute-chicken"

    def test_slugify_with_multiple_spaces(self):
        assert slugify("Chicken   Vindaloo") == "chicken-vindaloo"

    def test_slugify_with_underscores(self):
        assert slugify("Chicken_Vindaloo") == "chicken-vindaloo"

    def test_slugify_preserves_hyphens(self):
        assert slugify("Stir-Fry Recipe") == "stir-fry-recipe"

    def test_slugify_strips_leading_trailing_hyphens(self):
        assert slugify("  Recipe Name  ") == "recipe-name"

    def test_slugify_empty_string(self):
        assert slugify("") == ""

    def test_slugify_with_apostrophes(self):
        assert slugify("Grandma's Old-Fashioned Pie") == "grandmas-old-fashioned-pie"


class TestStripMarkdownFences:
    """Tests for stripping markdown code fences from model output."""

    def test_strip_fences_with_markdown_tag(self):
        content = "```markdown\n# Recipe\n\nRating: 8/10\n```"
        result = strip_markdown_fences(content)
        assert result == "# Recipe\n\nRating: 8/10"

    def test_strip_fences_without_language_tag(self):
        content = "```\n# Recipe\n\nRating: 8/10\n```"
        result = strip_markdown_fences(content)
        assert result == "# Recipe\n\nRating: 8/10"

    def test_no_fences_unchanged(self):
        content = "# Recipe\n\nRating: 8/10"
        result = strip_markdown_fences(content)
        assert result == "# Recipe\n\nRating: 8/10"

    def test_strip_fences_with_whitespace(self):
        content = "  ```markdown\n# Recipe\n```  "
        result = strip_markdown_fences(content)
        assert result == "# Recipe"


class TestExtractRecipeName:
    """Tests for extracting recipe names from transformed content."""

    def test_extract_name_basic(self):
        content = "# African Curried Soup\n\nRating: 8/10\n\n## Ingredients"
        assert extract_recipe_name(content) == "African Curried Soup"

    def test_extract_name_with_extra_spaces(self):
        content = "#   Chicken Vindaloo  \n\nRating: 7/10"
        assert extract_recipe_name(content) == "Chicken Vindaloo"

    def test_extract_name_no_header(self):
        content = "Rating: 8/10\n\n## Ingredients"
        assert extract_recipe_name(content) == "unknown-recipe"

    def test_extract_name_multiple_headers(self):
        content = "# Main Recipe\n\n## Ingredients\n\n# Another Header"
        assert extract_recipe_name(content) == "Main Recipe"


class TestFileExtensions:
    """Tests for file extension sets."""

    def test_markdown_extensions(self):
        assert ".md" in MARKDOWN_EXTENSIONS
        assert ".markdown" in MARKDOWN_EXTENSIONS
        assert ".txt" in MARKDOWN_EXTENSIONS

    def test_pdf_extensions(self):
        assert ".pdf" in PDF_EXTENSIONS

    def test_image_extensions(self):
        assert ".jpg" in IMAGE_EXTENSIONS
        assert ".jpeg" in IMAGE_EXTENSIONS
        assert ".png" in IMAGE_EXTENSIONS
        assert ".gif" in IMAGE_EXTENSIONS
        assert ".webp" in IMAGE_EXTENSIONS


class TestGetRawRecipes:
    """Tests for getting raw recipe files."""

    def test_get_raw_recipes_returns_list(self, tmp_path, monkeypatch):
        # Create temp directory with test files
        raw_dir = tmp_path / "raw-recipes"
        raw_dir.mkdir()
        (raw_dir / "test1.md").write_text("# Test 1")
        (raw_dir / "test2.pdf").write_text("fake pdf")
        (raw_dir / "test3.jpg").write_text("fake image")
        (raw_dir / "ignore.xyz").write_text("ignored")

        # Monkeypatch the RAW_RECIPES_DIR
        import transform_recipes

        monkeypatch.setattr(transform_recipes, "RAW_RECIPES_DIR", raw_dir)

        recipes = get_raw_recipes()

        assert len(recipes) == 3
        names = [r.name for r in recipes]
        assert "test1.md" in names
        assert "test2.pdf" in names
        assert "test3.jpg" in names
        assert "ignore.xyz" not in names


class TestProcessedManifest:
    """Tests for the manifest that tracks already-processed recipes.

    main() skips any raw file whose name is already a key in
    _processed_manifest.json (raw filename -> processed filename).
    """

    def test_load_manifest_returns_empty_dict_when_missing(self, tmp_path, monkeypatch):
        import transform_recipes

        monkeypatch.setattr(transform_recipes, "MANIFEST_FILE", tmp_path / "_processed_manifest.json")

        assert load_manifest() == {}

    def test_save_then_load_manifest_round_trips(self, tmp_path, monkeypatch):
        import transform_recipes

        monkeypatch.setattr(transform_recipes, "MANIFEST_FILE", tmp_path / "_processed_manifest.json")
        manifest = {
            "chicken_vindaloo.pdf": "chicken-vindaloo.md",
            "african soup.jpg": "african-curried-soup.md",
        }

        save_manifest(manifest)

        assert load_manifest() == manifest


class TestMissingRatingsDetection:
    """Tests for detecting missing ratings in transformed content."""

    def test_missing_rating_detected(self):
        content = "# Test Recipe\n\nRating: [MISSING]\n\n## Ingredients"
        assert "[MISSING]" in content

    def test_rating_present(self):
        content = "# Test Recipe\n\nRating: 8/10\n\n## Ingredients"
        assert "[MISSING]" not in content


class TestProcessRecipeMocked:
    """Tests for recipe processing with mocked API calls."""

    @patch("transform_recipes.call_model_text")
    def test_process_markdown_calls_model_text(self, mock_model, tmp_path):
        from transform_recipes import process_markdown

        # Create a test markdown file
        test_file = tmp_path / "test.md"
        test_file.write_text("# Test Recipe\n\nIngredients:\n- 1 cup flour")

        mock_model.return_value = (
            "# Test Recipe\n\nRating: [MISSING]\n\n## Ingredients\n\n- 1 cup flour"
        )

        result = process_markdown(test_file, "Test Recipe")

        mock_model.assert_called_once()
        assert mock_model.call_args.args[1] == "Test Recipe"
        assert "# Test Recipe" in result

    @patch("transform_recipes.call_model_vision")
    @patch("transform_recipes.convert_from_path")
    def test_process_pdf_calls_model_vision(self, mock_convert, mock_model, tmp_path):
        from PIL import Image
        from transform_recipes import process_pdf

        # Create a test PDF path (we'll mock the conversion)
        test_file = tmp_path / "test.pdf"
        test_file.write_text("fake pdf content")

        # Mock PDF to image conversion
        mock_image = MagicMock(spec=Image.Image)
        mock_image.save = MagicMock()
        mock_convert.return_value = [mock_image]

        mock_model.return_value = "# PDF Recipe\n\nRating: 7/10\n\n## Ingredients"

        result = process_pdf(test_file, "PDF Recipe")

        mock_convert.assert_called_once()
        mock_model.assert_called_once()
        assert mock_model.call_args.args[1] == "PDF Recipe"
        assert "# PDF Recipe" in result

    @patch("transform_recipes.call_model_vision")
    def test_process_image_calls_model_vision(self, mock_model, tmp_path):
        from transform_recipes import process_image

        # Create a minimal valid PNG file
        test_file = tmp_path / "test.png"
        # Minimal PNG header
        png_header = b"\x89PNG\r\n\x1a\n"
        test_file.write_bytes(png_header + b"\x00" * 100)

        mock_model.return_value = "# Image Recipe\n\nRating: 9/10\n\n## Ingredients"

        result = process_image(test_file, "Image Recipe")

        mock_model.assert_called_once()
        assert mock_model.call_args.args[1] == "Image Recipe"
        assert "# Image Recipe" in result


class TestSaveProcessedRecipe:
    """Tests for saving processed recipes."""

    def test_save_processed_recipe_names_file_from_original_filename(self, tmp_path, monkeypatch):
        # The output name comes from the raw file's name, not the LLM's H1 header,
        # so the user's own naming survives the transform.
        import transform_recipes
        from transform_recipes import save_processed_recipe

        monkeypatch.setattr(transform_recipes, "PROCESSED_RECIPES_DIR", tmp_path)

        content = "# Curried Peanut Soup\n\nRating: 8/10\n\n## Ingredients"
        original_path = Path("/fake/path/African Curried Soup.md")

        output_path = save_processed_recipe(content, original_path)

        assert output_path.exists()
        assert output_path.name == "african-curried-soup.md"
        assert output_path.read_text() == content


def _mock_client_returning(content, finish_reason="stop"):
    """Build a mock OpenAI client whose chat completion returns `content`."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(message=MagicMock(content=content), finish_reason=finish_reason)
    ]
    mock_client.chat.completions.create.return_value = mock_response
    return mock_client


class TestModelCalls:
    """gpt-6-luna rejects temperature/top_p/max_tokens and can return empty text."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda tr: tr.call_model_text("raw recipe", "Soup"),
            lambda tr: tr.call_model_vision(["aGk="], "Soup", "image/jpeg"),
        ],
    )
    def test_sends_only_supported_parameters(self, call, monkeypatch):
        import transform_recipes

        mock_client = _mock_client_returning("# Soup")
        monkeypatch.setattr(transform_recipes, "client", mock_client)

        assert call(transform_recipes) == "# Soup"

        kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "gpt-6-luna"
        assert kwargs["max_completion_tokens"] == transform_recipes.MAX_COMPLETION_TOKENS
        for rejected in ("temperature", "top_p", "max_tokens"):
            assert rejected not in kwargs

    @pytest.mark.parametrize("content", [None, "", "   \n"])
    def test_empty_reply_raises(self, content, monkeypatch):
        import transform_recipes

        monkeypatch.setattr(transform_recipes, "client", _mock_client_returning(content))

        with pytest.raises(RuntimeError, match="empty response"):
            transform_recipes.call_model_text("raw recipe", "Soup")

    def test_cut_off_reply_raises(self, monkeypatch):
        import transform_recipes

        mock_client = _mock_client_returning("# Soup\n- half a", finish_reason="length")
        monkeypatch.setattr(transform_recipes, "client", mock_client)

        with pytest.raises(RuntimeError, match="cut off"):
            transform_recipes.call_model_text("raw recipe", "Soup")

"""
Integration Tests for Survey System

Tests the complete survey system including config, rater, and simulator.
"""

import asyncio
import pytest
from pathlib import Path
import json

from src.config import (
    load_config,
    load_personas,
    load_content,
    save_json,
    Config,
)
from src.llm.openai_client import OpenAIClient
from src.ssr.rater import SSRRater, SSRRating
from src.survey.simulator import SurveySimulator, SurveyResult


class TestConfig:
    """Test configuration module."""

    def test_load_config_from_env(self, monkeypatch):
        """Test loading config from environment variables."""
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
        monkeypatch.setenv("SURVEY_REPETITIONS", "5")

        config = load_config()

        assert config.openai_api_key == "test-key"
        assert config.llm_model == "gpt-4o-mini"
        assert config.survey_repetitions == 5

    def test_config_validates_api_key(self):
        """Test that config requires API key."""
        with pytest.raises(ValueError, match="API key is required"):
            Config(openai_api_key="")

    def test_load_personas(self, tmp_path):
        """Test loading personas from JSON."""
        # Create test personas file
        personas_data = {
            "personas": [
                {
                    "id": "p1",
                    "name": "Test User",
                    "age": 30,
                    "occupation": "Developer",
                }
            ]
        }

        personas_file = tmp_path / "personas.json"
        save_json(personas_data, personas_file)

        # Load and verify
        personas = load_personas(personas_file)

        assert len(personas) == 1
        assert personas[0]["id"] == "p1"
        assert personas[0]["name"] == "Test User"

    def test_load_personas_validates_structure(self, tmp_path):
        """Test persona validation."""
        # Invalid structure (missing required field)
        invalid_data = {
            "personas": [
                {"name": "Test"}  # Missing 'id'
            ]
        }

        personas_file = tmp_path / "invalid.json"
        save_json(invalid_data, personas_file)

        with pytest.raises(ValueError, match="missing required field: id"):
            load_personas(personas_file)

    def test_load_content(self, tmp_path):
        """Test loading content from JSON."""
        content_data = {
            "contents": [
                {
                    "id": "c1",
                    "title": "Test Article",
                    "description": "Test description",
                }
            ]
        }

        content_file = tmp_path / "content.json"
        save_json(content_data, content_file)

        contents = load_content(content_file)

        assert len(contents) == 1
        assert contents[0]["id"] == "c1"
        assert contents[0]["title"] == "Test Article"


class TestSSRRater:
    """Test SSR Rater functionality."""

    @pytest.fixture
    def mock_client(self, monkeypatch):
        """Create mock OpenAI client."""
        class MockClient:
            async def generate_response(self, prompt, **kwargs):
                return "This is a great article! I would definitely return."

            async def get_embedding(self, text, **kwargs):
                # Return simple normalized vector
                return [0.5, 0.5, 0.5, 0.5]

            async def batch_embed(self, texts, **kwargs):
                return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

            async def close(self):
                pass

        return MockClient()

    @pytest.mark.asyncio
    async def test_rater_initialization(self, mock_client):
        """Test SSRRater initialization."""
        rater = SSRRater(mock_client, temperature=1.0, cache_anchors=False)

        assert rater.temperature == 1.0
        assert rater.client == mock_client
        assert len(rater.anchors) == 5

    @pytest.mark.asyncio
    async def test_rater_temperature_validation(self, mock_client):
        """Test temperature validation."""
        with pytest.raises(ValueError, match="Temperature must be positive"):
            SSRRater(mock_client, temperature=0)

        with pytest.raises(ValueError, match="Temperature must be positive"):
            SSRRater(mock_client, temperature=-1)

    @pytest.mark.asyncio
    async def test_generate_persona_response(self, mock_client):
        """Test response generation."""
        rater = SSRRater(mock_client, temperature=1.0, cache_anchors=False)

        persona = {
            "id": "p1",
            "name": "Test User",
            "occupation": "Developer",
        }

        content = {
            "id": "c1",
            "title": "Test Article",
            "description": "About testing",
        }

        response = await rater.generate_persona_response(persona, content)

        assert isinstance(response, str)
        assert len(response) > 0

    @pytest.mark.asyncio
    async def test_persona_response_requires_fields(self, mock_client):
        """Test that response generation validates required fields."""
        rater = SSRRater(mock_client, temperature=1.0, cache_anchors=False)

        # Missing required persona field
        with pytest.raises(ValueError, match="Persona missing required field"):
            await rater.generate_persona_response(
                {"id": "p1"},  # Missing 'name' and 'occupation'
                {"id": "c1", "title": "Test", "description": "Test"}
            )

        # Missing required content field
        with pytest.raises(ValueError, match="Content missing required field"):
            await rater.generate_persona_response(
                {"id": "p1", "name": "Test", "occupation": "Dev"},
                {"id": "c1"}  # Missing 'title' and 'description'
            )

    @pytest.mark.asyncio
    async def test_rate_returns_ssr_rating(self, mock_client):
        """Test that rate() returns complete SSRRating."""
        rater = SSRRater(mock_client, temperature=1.0, cache_anchors=False)

        persona = {
            "id": "p1",
            "name": "Test User",
            "occupation": "Developer",
        }

        content = {
            "id": "c1",
            "title": "Test Article",
            "description": "About testing",
        }

        rating = await rater.rate(persona, content)

        assert isinstance(rating, SSRRating)
        assert isinstance(rating.text_response, str)
        assert isinstance(rating.expected_rating, float)
        assert 1.0 <= rating.expected_rating <= 5.0
        assert 1 <= rating.most_likely_rating <= 5
        assert len(rating.probability_distribution) == 5
        assert len(rating.anchor_similarities) == 5

        # Probabilities should sum to ~1.0
        prob_sum = sum(rating.probability_distribution.values())
        assert abs(prob_sum - 1.0) < 0.01


class TestSurveySimulator:
    """Test Survey Simulator functionality."""

    @pytest.fixture
    def mock_rater(self, monkeypatch):
        """Create mock SSRRater."""
        class MockRater:
            async def rate(self, persona, content, **kwargs):
                return SSRRating(
                    text_response="Mock response",
                    response_embedding=[0.5] * 4,
                    anchor_embeddings={i: [0.5] * 4 for i in range(1, 6)},
                    anchor_similarities={1: 0.4, 2: 0.5, 3: 0.6, 4: 0.7, 5: 0.8},
                    probability_distribution={1: 0.05, 2: 0.10, 3: 0.20, 4: 0.35, 5: 0.30},
                    expected_rating=3.75,
                    most_likely_rating=4,
                )

        return MockRater()

    def test_simulator_initialization(self, mock_rater):
        """Test simulator initialization."""
        personas = [{"id": "p1", "name": "Test"}]
        contents = [{"id": "c1", "title": "Test"}]

        simulator = SurveySimulator(
            ssr_rater=mock_rater,
            personas=personas,
            contents=contents,
            repetitions=2,
        )

        assert simulator.repetitions == 2
        assert len(simulator.personas) == 1
        assert len(simulator.contents) == 1
        assert simulator.total_evaluations == 2  # 1×1×2

    def test_simulator_validates_inputs(self, mock_rater):
        """Test input validation."""
        # Empty personas
        with pytest.raises(ValueError, match="Personas list cannot be empty"):
            SurveySimulator(mock_rater, [], [{"id": "c1"}], 2)

        # Empty contents
        with pytest.raises(ValueError, match="Contents list cannot be empty"):
            SurveySimulator(mock_rater, [{"id": "p1"}], [], 2)

        # Invalid repetitions
        with pytest.raises(ValueError, match="Repetitions must be >= 1"):
            SurveySimulator(mock_rater, [{"id": "p1"}], [{"id": "c1"}], 0)

    @pytest.mark.asyncio
    async def test_run_survey(self, mock_rater, tmp_path):
        """Test running a complete survey."""
        personas = [
            {"id": "p1", "name": "User 1"},
            {"id": "p2", "name": "User 2"},
        ]
        contents = [
            {"id": "c1", "title": "Article 1"},
        ]

        simulator = SurveySimulator(
            ssr_rater=mock_rater,
            personas=personas,
            contents=contents,
            repetitions=2,
        )

        output_dir = tmp_path / "results"
        results = await simulator.run_survey(output_dir, save_frequency=2)

        # Verify results
        assert len(results) == 4  # 2 personas × 1 content × 2 reps
        assert all(isinstance(r, SurveyResult) for r in results)

        # Verify files were created
        assert output_dir.exists()
        json_files = list(output_dir.glob("survey_results_*.json"))
        csv_files = list(output_dir.glob("survey_results_*.csv"))
        summary_files = list(output_dir.glob("survey_summary_*.json"))

        assert len(json_files) >= 1
        assert len(csv_files) >= 1
        assert len(summary_files) >= 1

    @pytest.mark.asyncio
    async def test_survey_result_structure(self, mock_rater):
        """Test SurveyResult data structure."""
        personas = [{"id": "p1", "name": "Test User", "occupation": "Dev"}]
        contents = [{"id": "c1", "title": "Test Article", "description": "Test"}]

        simulator = SurveySimulator(mock_rater, personas, contents, repetitions=1)

        # Create single result
        rating = await mock_rater.rate(personas[0], contents[0])
        result = SurveyResult.from_rating(
            persona=personas[0],
            content=contents[0],
            repetition=1,
            rating=rating,
        )

        assert result.persona_id == "p1"
        assert result.persona_name == "Test User"
        assert result.content_id == "c1"
        assert result.content_title == "Test Article"
        assert result.repetition == 1
        assert result.expected_rating == 3.75
        assert result.most_likely_rating == 4

        # Test serialization
        result_dict = result.to_dict()
        assert isinstance(result_dict, dict)
        assert "timestamp" in result_dict
        assert "probability_distribution" in result_dict


@pytest.mark.integration
class TestFullIntegration:
    """Integration tests for complete workflow."""

    @pytest.mark.asyncio
    @pytest.mark.skip(reason="Requires OpenAI API key")
    async def test_end_to_end_workflow(self, tmp_path):
        """Test complete end-to-end workflow (requires API key)."""
        # This test is skipped by default to avoid API costs
        # Run with: pytest -m integration --run-integration

        # Setup
        config = load_config()
        client = OpenAIClient(api_key=config.openai_api_key)
        rater = SSRRater(client, temperature=1.0, cache_anchors=True)

        # Minimal test data
        personas = [{
            "id": "test_p1",
            "name": "Test User",
            "occupation": "Developer",
            "interests": ["AI", "coding"],
        }]

        contents = [{
            "id": "test_c1",
            "title": "Test Article",
            "description": "About AI development",
            "key_topics": ["LLM", "tools"],
        }]

        # Run survey
        simulator = SurveySimulator(rater, personas, contents, repetitions=1)
        output_dir = tmp_path / "integration_results"

        try:
            results = await simulator.run_survey(output_dir)

            # Verify
            assert len(results) == 1
            assert 1.0 <= results[0].expected_rating <= 5.0

            # Verify files
            assert output_dir.exists()
            assert len(list(output_dir.glob("*.json"))) >= 2
            assert len(list(output_dir.glob("*.csv"))) >= 1

        finally:
            await client.close()


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])

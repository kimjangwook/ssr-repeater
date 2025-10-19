"""
Unit tests for SSR modules (anchor, similarity, rating).

Tests the Semantic Similarity Rating algorithm implementation including:
- Anchor statement validation
- Cosine similarity calculations
- Softmax probability normalization
- Expected value calculations
- SSRRater class functionality

Run with: pytest tests/test_ssr_modules.py -v
"""

import pytest
import numpy as np
from unittest.mock import AsyncMock, MagicMock, patch

# Import SSR modules
from src.ssr.anchor import (
    RETURN_INTENT_ANCHORS,
    get_anchor_text,
    get_all_anchors,
    validate_anchors,
)
from src.ssr.similarity import (
    cosine_similarity,
    softmax,
    calculate_expected_value,
    pairwise_cosine_similarity,
)
from src.ssr.rating import SSRRater, SSRResult


# ============================================================================
# Anchor Module Tests
# ============================================================================


class TestAnchorModule:
    """Test suite for anchor.py module."""

    def test_anchor_count(self):
        """Test that we have exactly 5 anchors (Likert 1-5)."""
        assert len(RETURN_INTENT_ANCHORS) == 5

    def test_anchor_keys(self):
        """Test that anchor keys are 1, 2, 3, 4, 5."""
        assert set(RETURN_INTENT_ANCHORS.keys()) == {1, 2, 3, 4, 5}

    def test_anchor_texts_not_empty(self):
        """Test that all anchor texts are non-empty."""
        for rating, text in RETURN_INTENT_ANCHORS.items():
            assert text, f"Anchor {rating} is empty"
            assert len(text.strip()) > 0, f"Anchor {rating} is whitespace only"

    def test_validate_anchors(self):
        """Test anchor validation function."""
        assert validate_anchors() is True

    def test_get_anchor_text(self):
        """Test getting individual anchor texts."""
        for rating in range(1, 6):
            text = get_anchor_text(rating)
            assert text == RETURN_INTENT_ANCHORS[rating]

    def test_get_anchor_text_invalid_rating(self):
        """Test that invalid ratings raise ValueError."""
        with pytest.raises(ValueError):
            get_anchor_text(0)
        with pytest.raises(ValueError):
            get_anchor_text(6)

    def test_get_all_anchors(self):
        """Test getting all anchors returns a copy."""
        anchors = get_all_anchors()
        assert anchors == RETURN_INTENT_ANCHORS
        assert anchors is not RETURN_INTENT_ANCHORS  # Should be a copy

    def test_anchor_content_quality(self):
        """Test that anchors contain expected behavioral indicators."""
        all_text = " ".join(RETURN_INTENT_ANCHORS.values()).lower()

        # Check for key behavioral indicators
        assert "bookmark" in all_text
        assert "subscribe" in all_text or "follow" in all_text
        assert "share" in all_text


# ============================================================================
# Similarity Module Tests
# ============================================================================


class TestSimilarityModule:
    """Test suite for similarity.py module."""

    def test_cosine_similarity_identical_vectors(self):
        """Test that identical vectors have similarity = 1.0."""
        v = [1.0, 2.0, 3.0]
        similarity = cosine_similarity(v, v)
        assert np.isclose(similarity, 1.0)

    def test_cosine_similarity_orthogonal_vectors(self):
        """Test that orthogonal vectors have similarity = 0.0."""
        v1 = [1.0, 0.0, 0.0]
        v2 = [0.0, 1.0, 0.0]
        similarity = cosine_similarity(v1, v2)
        assert np.isclose(similarity, 0.0)

    def test_cosine_similarity_opposite_vectors(self):
        """Test that opposite vectors have similarity = -1.0."""
        v1 = [1.0, 2.0, 3.0]
        v2 = [-1.0, -2.0, -3.0]
        similarity = cosine_similarity(v1, v2)
        assert np.isclose(similarity, -1.0)

    def test_cosine_similarity_known_value(self):
        """Test cosine similarity with known result."""
        v1 = [1.0, 2.0, 3.0]
        v2 = [2.0, 3.0, 4.0]
        similarity = cosine_similarity(v1, v2)
        expected = 0.9926  # Pre-calculated
        assert np.isclose(similarity, expected, atol=0.001)

    def test_cosine_similarity_empty_vectors(self):
        """Test that empty vectors raise ValueError."""
        with pytest.raises(ValueError):
            cosine_similarity([], [])

    def test_cosine_similarity_different_dimensions(self):
        """Test that different dimension vectors raise ValueError."""
        with pytest.raises(ValueError):
            cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])

    def test_cosine_similarity_zero_vector(self):
        """Test that zero vectors raise ZeroDivisionError."""
        with pytest.raises(ZeroDivisionError):
            cosine_similarity([0.0, 0.0, 0.0], [1.0, 2.0, 3.0])

    def test_softmax_sums_to_one(self):
        """Test that softmax output sums to 1.0."""
        values = [0.8, 0.6, 0.4, 0.3, 0.2]
        probs = softmax(values)
        assert np.isclose(probs.sum(), 1.0)

    def test_softmax_all_positive(self):
        """Test that softmax output is all positive."""
        values = [0.8, 0.6, 0.4, 0.3, 0.2]
        probs = softmax(values)
        assert np.all(probs > 0)

    def test_softmax_preserves_order(self):
        """Test that softmax preserves relative ordering."""
        values = [0.8, 0.6, 0.4, 0.3, 0.2]
        probs = softmax(values)
        # Highest value should have highest probability
        assert probs[0] > probs[1] > probs[2] > probs[3] > probs[4]

    def test_softmax_temperature_effect(self):
        """Test that temperature affects distribution sharpness."""
        values = [0.8, 0.6, 0.4, 0.3, 0.2]

        # Low temperature (sharper distribution)
        probs_low = softmax(values, temperature=0.5)
        # High temperature (flatter distribution)
        probs_high = softmax(values, temperature=2.0)

        # Low temp should be more peaked (higher max, lower min)
        assert probs_low.max() > probs_high.max()
        assert probs_low.min() < probs_high.min()

    def test_softmax_empty_values(self):
        """Test that empty values raise ValueError."""
        with pytest.raises(ValueError):
            softmax([])

    def test_softmax_invalid_temperature(self):
        """Test that non-positive temperature raises ValueError."""
        with pytest.raises(ValueError):
            softmax([0.5, 0.3], temperature=0)
        with pytest.raises(ValueError):
            softmax([0.5, 0.3], temperature=-1)

    def test_calculate_expected_value(self):
        """Test expected value calculation."""
        values = [1, 2, 3, 4, 5]
        probs = [0.1, 0.2, 0.3, 0.3, 0.1]
        expected = calculate_expected_value(values, probs)
        # E[X] = 1*0.1 + 2*0.2 + 3*0.3 + 4*0.3 + 5*0.1 = 3.1
        assert np.isclose(expected, 3.1)

    def test_calculate_expected_value_mismatched_lengths(self):
        """Test that mismatched lengths raise ValueError."""
        with pytest.raises(ValueError):
            calculate_expected_value([1, 2, 3], [0.5, 0.5])

    def test_calculate_expected_value_invalid_probabilities(self):
        """Test that probabilities not summing to 1.0 raise ValueError."""
        with pytest.raises(ValueError):
            calculate_expected_value([1, 2, 3], [0.3, 0.3, 0.3])

    def test_pairwise_cosine_similarity(self):
        """Test pairwise similarity matrix calculation."""
        vectors = [[1, 0], [0, 1], [1, 1]]
        sim_matrix = pairwise_cosine_similarity(vectors)

        # Check shape
        assert sim_matrix.shape == (3, 3)

        # Check diagonal is all 1s
        assert np.allclose(np.diag(sim_matrix), 1.0)

        # Check symmetry
        assert np.allclose(sim_matrix, sim_matrix.T)

        # Check specific values
        assert np.isclose(sim_matrix[0, 1], 0.0)  # Orthogonal
        assert np.isclose(sim_matrix[0, 2], 1 / np.sqrt(2))  # 45 degrees


# ============================================================================
# Rating Module Tests
# ============================================================================


class TestSSRResult:
    """Test suite for SSRResult dataclass."""

    def test_ssr_result_creation(self):
        """Test creating an SSRResult instance."""
        result = SSRResult(
            text_response="Test response",
            response_embedding=[0.1, 0.2, 0.3],
            anchor_similarities={1: 0.2, 2: 0.4, 3: 0.6, 4: 0.8, 5: 0.9},
            probability_distribution=[0.1, 0.2, 0.3, 0.25, 0.15],
            expected_rating=3.2,
            most_likely_rating=3,
            metadata={"persona": "test"},
        )

        assert result.text_response == "Test response"
        assert result.expected_rating == 3.2
        assert result.most_likely_rating == 3
        assert result.metadata["persona"] == "test"

    def test_ssr_result_to_dict(self):
        """Test converting SSRResult to dictionary."""
        result = SSRResult(
            text_response="Test",
            response_embedding=[0.1, 0.2],
            anchor_similarities={1: 0.2, 2: 0.4, 3: 0.6, 4: 0.8, 5: 0.9},
            probability_distribution=[0.2, 0.2, 0.2, 0.2, 0.2],
            expected_rating=3.0,
            most_likely_rating=3,
        )

        result_dict = result.to_dict()
        assert isinstance(result_dict, dict)
        assert result_dict["text_response"] == "Test"
        assert result_dict["expected_rating"] == 3.0


class TestSSRRater:
    """Test suite for SSRRater class."""

    @pytest.fixture
    def mock_openai_client(self):
        """Create a mock OpenAI client."""
        client = MagicMock()

        # Mock embeddings.create (async)
        async def mock_embed(*args, **kwargs):
            # Return mock embeddings with proper structure
            num_inputs = len(kwargs.get("input", []))
            embeddings = [
                MagicMock(embedding=[0.1, 0.2, 0.3] * (i + 1)) for i in range(num_inputs)
            ]
            return MagicMock(data=embeddings)

        client.embeddings.create = AsyncMock(side_effect=mock_embed)

        # Mock chat.completions.create (async)
        async def mock_chat(*args, **kwargs):
            return MagicMock(
                choices=[
                    MagicMock(
                        message=MagicMock(
                            content="This is a great blog! I will definitely return."
                        )
                    )
                ]
            )

        client.chat.completions.create = AsyncMock(side_effect=mock_chat)

        return client

    def test_ssr_rater_initialization(self, mock_openai_client):
        """Test SSRRater initialization."""
        rater = SSRRater(mock_openai_client, RETURN_INTENT_ANCHORS)

        assert rater.client == mock_openai_client
        assert rater.anchors == RETURN_INTENT_ANCHORS
        assert rater._initialized is False

    def test_ssr_rater_invalid_anchors(self, mock_openai_client):
        """Test that invalid anchors raise ValueError."""
        invalid_anchors = {1: "text", 2: "text"}  # Missing 3, 4, 5

        with pytest.raises(ValueError):
            SSRRater(mock_openai_client, invalid_anchors)

    @pytest.mark.asyncio
    async def test_initialize_anchors(self, mock_openai_client):
        """Test anchor initialization."""
        rater = SSRRater(mock_openai_client, RETURN_INTENT_ANCHORS)

        await rater.initialize_anchors()

        assert rater._initialized is True
        assert len(rater.anchor_embeddings) == 5
        for rating in range(1, 6):
            assert rating in rater.anchor_embeddings

    @pytest.mark.asyncio
    async def test_evaluate_without_initialization(self, mock_openai_client):
        """Test that evaluate raises error if not initialized."""
        rater = SSRRater(mock_openai_client, RETURN_INTENT_ANCHORS)

        persona = {"name": "Test"}
        content = {"title": "Test"}
        prompt = "Test prompt"

        with pytest.raises(RuntimeError):
            await rater.evaluate(persona, content, prompt)

    @pytest.mark.asyncio
    async def test_evaluate_success(self, mock_openai_client):
        """Test successful evaluation."""
        rater = SSRRater(mock_openai_client, RETURN_INTENT_ANCHORS)
        await rater.initialize_anchors()

        persona = {"name": "Alex", "occupation": "Developer"}
        content = {"title": "Test Blog", "description": "Test content"}
        prompt = "You are {name}, a {occupation}. Evaluate: {title}"

        result = await rater.evaluate(persona, content, prompt)

        assert isinstance(result, SSRResult)
        assert result.text_response
        assert len(result.response_embedding) > 0
        assert len(result.anchor_similarities) == 5
        assert len(result.probability_distribution) == 5
        assert 1 <= result.expected_rating <= 5
        assert 1 <= result.most_likely_rating <= 5

    def test_fill_prompt(self, mock_openai_client):
        """Test prompt template filling."""
        rater = SSRRater(mock_openai_client, RETURN_INTENT_ANCHORS)

        persona = {"name": "Alex", "age": 30}
        content = {"title": "Test Blog"}
        template = "Hello {name}, age {age}. Read: {title}"

        filled = rater._fill_prompt(template, persona, content)

        assert filled == "Hello Alex, age 30. Read: Test Blog"

    def test_fill_prompt_missing_placeholder(self, mock_openai_client):
        """Test that missing placeholders raise ValueError."""
        rater = SSRRater(mock_openai_client, RETURN_INTENT_ANCHORS)

        persona = {"name": "Alex"}
        content = {"title": "Test"}
        template = "Hello {name} from {location}"  # Missing 'location'

        with pytest.raises(ValueError):
            rater._fill_prompt(template, persona, content)


# ============================================================================
# Integration Tests
# ============================================================================


class TestSSRIntegration:
    """Integration tests for complete SSR workflow."""

    @pytest.mark.asyncio
    async def test_complete_ssr_workflow(self):
        """Test complete SSR evaluation workflow with mocks."""
        # Create mock client
        client = MagicMock()

        # Mock embeddings
        async def mock_embed(*args, **kwargs):
            num_inputs = len(kwargs.get("input", []))
            # Generate different embeddings for different inputs
            embeddings = []
            for i in range(num_inputs):
                # Create embeddings with some variation
                base = [0.1, 0.2, 0.3, 0.4, 0.5]
                varied = [x * (1 + i * 0.1) for x in base]
                embeddings.append(MagicMock(embedding=varied))
            return MagicMock(data=embeddings)

        client.embeddings.create = AsyncMock(side_effect=mock_embed)

        # Mock LLM response
        async def mock_chat(*args, **kwargs):
            return MagicMock(
                choices=[
                    MagicMock(
                        message=MagicMock(
                            content=(
                                "This blog provides excellent technical content "
                                "that is highly relevant to my work. I will "
                                "definitely bookmark and return regularly."
                            )
                        )
                    )
                ]
            )

        client.chat.completions.create = AsyncMock(side_effect=mock_chat)

        # Create rater and initialize
        rater = SSRRater(client, RETURN_INTENT_ANCHORS)
        await rater.initialize_anchors()

        # Prepare test data
        persona = {
            "name": "Alex Johnson",
            "age": 34,
            "occupation": "Senior Developer",
            "interests": "AI, Cloud Architecture",
        }
        content = {
            "title": "Claude Code Best Practices",
            "description": "Comprehensive guide to AI-powered development",
            "key_topics": ["Agent architecture", "Prompt engineering"],
        }
        prompt_template = """You are {name}, a {age}-year-old {occupation}.
        Interests: {interests}
        Evaluate the blog post titled "{title}": {description}
        Topics: {key_topics}

        Would you return to this blog?"""

        # Run evaluation
        result = await rater.evaluate(persona, content, prompt_template)

        # Verify results
        assert isinstance(result, SSRResult)
        assert result.text_response
        assert 1 <= result.expected_rating <= 5
        assert 1 <= result.most_likely_rating <= 5
        assert np.isclose(sum(result.probability_distribution), 1.0)

        # Check metadata
        assert result.metadata["persona_name"] == "Alex Johnson"
        assert result.metadata["content_title"] == "Claude Code Best Practices"

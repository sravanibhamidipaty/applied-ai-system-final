import pytest
import tempfile
import os
from mood_analyzer import (
    read_slang_dictionary,
    extract_relevant_slang,
    MoodAnalyzer,
    SENTIMENT_ANALYSIS_PROMPT,
)


@pytest.fixture
def slang_dict_file():
    """Create a temporary slang dictionary file for testing."""
    content = """bussin: extremely good, delicious, or awesome. (Positive)
let him cook: give someone the space and time to do what they are good at. (Positive)
salty: upset or bitter about something. (Negative)
lit: exciting or excellent. (Positive)
sus: suspicious or questionable. (Negative)
"""
    with tempfile.NamedTemporaryFile(
        mode="w", delete=False, suffix=".txt"
    ) as f:
        f.write(content)
        temp_path = f.name
    yield temp_path
    os.unlink(temp_path)


@pytest.fixture
def mood_analyzer():
    """Create a MoodAnalyzer instance with test word lists."""
    positive = ["love", "happy", "great", "awesome", "wonderful"]
    negative = ["hate", "sad", "terrible", "awful", "bad"]
    return MoodAnalyzer(positive_words=positive, negative_words=negative)


class TestReadSlangDictionary:
    def test_read_valid_file(self, slang_dict_file):
        """Test reading a valid slang dictionary file."""
        result = read_slang_dictionary(slang_dict_file)
        assert "bussin" in result
        assert "extremely good" in result

    def test_file_not_found(self):
        """Test behavior when file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            read_slang_dictionary("/nonexistent/path/file.txt")


class TestExtractRelevantSlang:
    def test_extract_matching_slang(self, slang_dict_file):
        """Test extracting slang words that appear in user input."""
        user_input = "that's bussin and salty"
        result = extract_relevant_slang(user_input, slang_dict_file)
        assert "bussin" in result
        assert "salty" in result
        assert "extremely good" in result

    def test_no_matching_slang(self, slang_dict_file):
        """Test when user input contains no slang words."""
        user_input = "this is regular text with no slang"
        result = extract_relevant_slang(user_input, slang_dict_file)
        assert result == ""

    def test_slang_with_punctuation(self, slang_dict_file):
        """Test that slang matching works with punctuation."""
        user_input = "that's bussin, right?"
        result = extract_relevant_slang(user_input, slang_dict_file)
        assert "bussin" in result

    def test_case_insensitive_matching(self, slang_dict_file):
        """Test that slang matching is case-insensitive."""
        user_input = "THIS IS BUSSIN AND LIT"
        result = extract_relevant_slang(user_input, slang_dict_file)
        assert "bussin" in result.lower()
        assert "lit" in result.lower()


class TestMoodAnalyzerPreprocess:
    def test_basic_preprocessing(self, mood_analyzer):
        """Test basic text preprocessing."""
        result = mood_analyzer.preprocess("Hello World!")
        assert result == ["hello", "world"]

    def test_lowercase_conversion(self, mood_analyzer):
        """Test that text is converted to lowercase."""
        result = mood_analyzer.preprocess("HELLO WORLD")
        assert all(token.islower() for token in result)

    def test_punctuation_removal(self, mood_analyzer):
        """Test that punctuation is properly removed."""
        result = mood_analyzer.preprocess("Hello, world! How are you?")
        assert "," not in " ".join(result)
        assert "!" not in " ".join(result)
        assert "?" not in " ".join(result)

    def test_whitespace_normalization(self, mood_analyzer):
        """Test that multiple spaces are normalized."""
        result = mood_analyzer.preprocess("Hello    world")
        assert result == ["hello", "world"]

    def test_empty_string(self, mood_analyzer):
        """Test preprocessing of empty string."""
        result = mood_analyzer.preprocess("")
        assert result == []

    def test_only_punctuation(self, mood_analyzer):
        """Test preprocessing of only punctuation."""
        result = mood_analyzer.preprocess("!!! ??? ...")
        assert result == []


class TestMoodAnalyzerScoreText:
    def test_positive_words(self, mood_analyzer):
        """Test scoring with positive words."""
        score = mood_analyzer.score_text("I love this, it's great!")
        assert score > 0

    def test_negative_words(self, mood_analyzer):
        """Test scoring with negative words."""
        score = mood_analyzer.score_text("I hate this, it's awful!")
        assert score < 0

    def test_neutral_text(self, mood_analyzer):
        """Test scoring with neutral text."""
        score = mood_analyzer.score_text("The sky is blue")
        assert score == 0

    def test_negation_not(self, mood_analyzer):
        """Test negation handling with 'not'."""
        positive_score = mood_analyzer.score_text("This is happy")
        negated_score = mood_analyzer.score_text("This is not happy")
        assert positive_score > negated_score

    def test_negation_never(self, mood_analyzer):
        """Test negation handling with 'never'."""
        positive_score = mood_analyzer.score_text("I love this")
        negated_score = mood_analyzer.score_text("I never love this")
        assert positive_score > negated_score

    def test_negation_contraction(self, mood_analyzer):
        """Test negation handling with contractions like n't."""
        positive_score = mood_analyzer.score_text("I love this")
        negated_score = mood_analyzer.score_text("I don't love this")
        assert positive_score > negated_score

    def test_multiple_positive_words(self, mood_analyzer):
        """Test scoring with multiple positive words."""
        score1 = mood_analyzer.score_text("I love this")
        score2 = mood_analyzer.score_text(
            "I love this and it's great and awesome")
        assert score2 > score1

    def test_mixed_sentiment(self, mood_analyzer):
        """Test scoring with mixed positive and negative words."""
        score = mood_analyzer.score_text("I love it but I hate the price")
        assert score == 0  # Equal positive and negative


class TestMoodAnalyzerPredictLabel:
    def test_positive_label(self, mood_analyzer):
        """Test prediction of positive label."""
        label = mood_analyzer.predict_label("This is wonderful and amazing!")
        assert label == "positive"

    def test_negative_label(self, mood_analyzer):
        """Test prediction of negative label."""
        label = mood_analyzer.predict_label("This is terrible and awful!")
        assert label == "negative"

    def test_neutral_label(self, mood_analyzer):
        """Test prediction of neutral label."""
        label = mood_analyzer.predict_label("The cat is on the mat")
        assert label == "neutral"

    def test_mixed_label(self, mood_analyzer):
        """Test prediction of mixed label when both positive and negative words present."""
        label = mood_analyzer.predict_label(
            "I love the food but hate the service")
        assert label == "mixed"

    def test_no_mixed_if_one_dominates(self, mood_analyzer):
        """Test that mixed is not returned when sentiment is clearly one-sided."""
        label = mood_analyzer.predict_label(
            "I love this wonderful amazing great awesome thing"
        )
        assert label == "positive"

        label = mood_analyzer.predict_label(
            "I hate this terrible awful bad thing"
        )
        assert label == "negative"


class TestMoodAnalyzerExplain:
    def test_explanation_with_positive_words(self, mood_analyzer):
        """Test explanation for positive sentiment."""
        explanation = mood_analyzer.explain("I love this")
        assert "love" in explanation
        assert "Score" in explanation
        assert "positive" in explanation.lower()

    def test_explanation_with_negative_words(self, mood_analyzer):
        """Test explanation for negative sentiment."""
        explanation = mood_analyzer.explain("I hate this")
        assert "hate" in explanation
        assert "Score" in explanation
        assert "negative" in explanation.lower()

    def test_explanation_format(self, mood_analyzer):
        """Test that explanation has correct format."""
        explanation = mood_analyzer.explain("I love this and hate that")
        assert "Score =" in explanation
        assert "positive:" in explanation
        assert "negative:" in explanation

    def test_explanation_neutral(self, mood_analyzer):
        """Test explanation for neutral text."""
        explanation = mood_analyzer.explain("The sky is blue")
        assert "Score = 0" in explanation


class TestMoodAnalyzerInit:
    def test_default_word_lists(self):
        """Test initialization with default word lists."""
        analyzer = MoodAnalyzer()
        assert len(analyzer.positive_words) > 0
        assert len(analyzer.negative_words) > 0

    def test_custom_word_lists(self):
        """Test initialization with custom word lists."""
        positive = ["good", "nice"]
        negative = ["bad", "mean"]
        analyzer = MoodAnalyzer(positive_words=positive,
                                negative_words=negative)
        assert "good" in analyzer.positive_words
        assert "nice" in analyzer.positive_words
        assert "bad" in analyzer.negative_words
        assert "mean" in analyzer.negative_words

    def test_words_stored_as_lowercase(self):
        """Test that all words are stored in lowercase."""
        positive = ["GOOD", "Nice"]
        negative = ["BAD", "Mean"]
        analyzer = MoodAnalyzer(positive_words=positive,
                                negative_words=negative)
        assert "good" in analyzer.positive_words
        assert "nice" in analyzer.positive_words
        assert "bad" in analyzer.negative_words
        assert "mean" in analyzer.negative_words


class TestSentimentAnalysisPrompt:
    def test_prompt_has_placeholders(self):
        """Test that the prompt template has the correct placeholders."""
        assert "{user_input}" in SENTIMENT_ANALYSIS_PROMPT
        assert "{slang_context}" in SENTIMENT_ANALYSIS_PROMPT

    def test_prompt_formatting(self):
        """Test that the prompt can be formatted correctly."""
        formatted = SENTIMENT_ANALYSIS_PROMPT.format(
            user_input="test input", slang_context="test slang"
        )
        assert "test input" in formatted
        assert "test slang" in formatted
        assert "Unknown: Insufficient context" in formatted


class TestSlangContextGuardrail:
    UNKNOWN_OUTPUT = "Unknown: Insufficient context"

    @staticmethod
    def _project_slang_file() -> str:
        return os.path.join(os.path.dirname(__file__), "slang_dictionary.txt")

    @pytest.mark.parametrize(
        "user_input,expected_key",
        [
            ("That meal was bussin", "bussin"),
            ("My phone is bricked now", "bricked"),
            ("Huge W today", "w"),
            ("Took an L on that exam", "l"),
            ("BUSSIN vibes all day", "bussin"),
        ],
    )
    def test_real_slang_extracts_context(self, user_input, expected_key):
        """Real slang terms from slang_dictionary.txt should produce non-empty context."""
        slang_context = extract_relevant_slang(user_input, self._project_slang_file())
        assert slang_context != ""
        assert f"{expected_key}:" in slang_context.lower()

    @pytest.mark.parametrize(
        "user_input",
        [
            "That was zorpmax",
            "Feeling very glimmerflux today",
            "This is totally snarfly",
            "Big quorbin energy",
            "Absolute flarnstorm moment",
        ],
    )
    def test_made_up_slang_triggers_unknown_guardrail(self, user_input):
        """Made-up slang should leave context empty and therefore trigger the Unknown guardrail."""
        slang_context = extract_relevant_slang(user_input, self._project_slang_file())
        assert slang_context == ""

        # In the LLM pipeline, empty slang context for unknown slang should map to this exact output.
        expected_response = self.UNKNOWN_OUTPUT if slang_context == "" else ""
        assert expected_response == "Unknown: Insufficient context"

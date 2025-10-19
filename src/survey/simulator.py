"""
Survey Simulator Module

Implements large-scale survey execution for SSR (Semantic Similarity Rating)
research. Runs surveys across all persona × content combinations with multiple
repetitions for reliability testing.

Features:
- Async execution for performance
- Progress tracking with tqdm
- Intermediate result saving (resilience against API failures)
- Comprehensive error handling and logging
- CSV and JSON export formats
"""

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import json
from dataclasses import dataclass, asdict
from tqdm.asyncio import tqdm
from loguru import logger
import pandas as pd

from src.ssr.rater import SSRRater, SSRRating
from src.llm.openai_client import OpenAIClient


@dataclass
class SurveyResult:
    """
    Container for a single survey evaluation result.

    Attributes:
        timestamp: When the evaluation was performed
        persona_id: Persona identifier
        persona_name: Persona name for readability
        content_id: Content identifier
        content_title: Content title for readability
        repetition: Repetition number (1-N)
        text_response: Raw LLM response
        probability_distribution: Probability for each rating (1-5)
        expected_rating: Expected value (weighted average)
        most_likely_rating: Mode of distribution
        anchor_similarities: Similarity scores to each anchor
    """

    timestamp: str
    persona_id: str
    persona_name: str
    content_id: str
    content_title: str
    repetition: int
    text_response: str
    probability_distribution: Dict[int, float]
    expected_rating: float
    most_likely_rating: int
    anchor_similarities: Dict[int, float]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @staticmethod
    def from_rating(
        persona: Dict[str, Any],
        content: Dict[str, Any],
        repetition: int,
        rating: SSRRating,
        timestamp: Optional[str] = None,
    ) -> "SurveyResult":
        """
        Create SurveyResult from SSRRating and metadata.

        Args:
            persona: Persona dictionary
            content: Content dictionary
            repetition: Repetition number
            rating: SSRRating object
            timestamp: Optional custom timestamp (default: now)

        Returns:
            SurveyResult instance
        """
        if timestamp is None:
            timestamp = datetime.now().isoformat()

        return SurveyResult(
            timestamp=timestamp,
            persona_id=persona.get("id", "unknown"),
            persona_name=persona.get("name", "Unknown"),
            content_id=content.get("id", "unknown"),
            content_title=content.get("title", "Unknown"),
            repetition=repetition,
            text_response=rating.text_response,
            probability_distribution=rating.probability_distribution,
            expected_rating=rating.expected_rating,
            most_likely_rating=rating.most_likely_rating,
            anchor_similarities=rating.anchor_similarities,
        )


class SurveySimulator:
    """
    Large-scale survey simulator for SSR research.

    Executes surveys across all persona × content combinations with multiple
    repetitions, tracking progress and saving intermediate results.

    Attributes:
        ssr_rater: SSRRater instance for evaluation
        personas: List of persona dictionaries
        contents: List of content dictionaries
        repetitions: Number of repetitions per combination
        results: List of accumulated survey results
    """

    def __init__(
        self,
        ssr_rater: SSRRater,
        personas: List[Dict[str, Any]],
        contents: List[Dict[str, Any]],
        repetitions: int = 3,
    ) -> None:
        """
        Initialize Survey Simulator.

        Args:
            ssr_rater: SSRRater instance for performing evaluations
            personas: List of persona dictionaries
            contents: List of content dictionaries
            repetitions: Number of times to repeat each combination (default: 3)

        Raises:
            ValueError: If personas/contents are empty or repetitions < 1
        """
        if not personas:
            raise ValueError("Personas list cannot be empty")

        if not contents:
            raise ValueError("Contents list cannot be empty")

        if repetitions < 1:
            raise ValueError(f"Repetitions must be >= 1, got {repetitions}")

        self.ssr_rater = ssr_rater
        self.personas = personas
        self.contents = contents
        self.repetitions = repetitions
        self.results: List[SurveyResult] = []

        self.total_evaluations = len(personas) * len(contents) * repetitions

        logger.info(
            f"SurveySimulator initialized: {len(personas)} personas × "
            f"{len(contents)} contents × {repetitions} repetitions = "
            f"{self.total_evaluations} total evaluations"
        )

    async def run_survey(
        self,
        output_dir: str | Path,
        save_frequency: int = 10,
        **kwargs: Any,
    ) -> List[SurveyResult]:
        """
        Run complete survey across all combinations with progress tracking.

        Features:
        - Async execution for performance
        - Progress bar with tqdm
        - Intermediate result saving every N evaluations
        - Error handling with logging (continues on individual failures)
        - Final results saved to CSV and JSON

        Args:
            output_dir: Directory to save results
            save_frequency: Save intermediate results every N evaluations (default: 10)
            **kwargs: Additional parameters passed to SSRRater.rate()

        Returns:
            List of all SurveyResult objects

        Raises:
            Exception: If output directory cannot be created or results cannot be saved
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Starting survey execution: {self.total_evaluations} evaluations")
        logger.info(f"Results will be saved to: {output_path}")

        # Create progress bar
        pbar = tqdm(
            total=self.total_evaluations,
            desc="Survey Progress",
            unit="eval",
        )

        evaluation_count = 0
        failed_count = 0

        try:
            # Iterate through all combinations
            for persona in self.personas:
                for content in self.contents:
                    for rep in range(1, self.repetitions + 1):
                        try:
                            # Perform single evaluation
                            result = await self._evaluate_single(
                                persona, content, rep, **kwargs
                            )

                            self.results.append(result)
                            evaluation_count += 1

                            # Save intermediate results periodically
                            if evaluation_count % save_frequency == 0:
                                self._save_intermediate_results(output_path)

                        except Exception as e:
                            failed_count += 1
                            logger.error(
                                f"Failed evaluation for persona={persona.get('id')}, "
                                f"content={content.get('id')}, rep={rep}: {e}"
                            )
                            # Continue with next evaluation

                        finally:
                            pbar.update(1)

                            # Small delay to avoid rate limiting
                            await asyncio.sleep(0.1)

        finally:
            pbar.close()

        # Save final results
        logger.info(
            f"Survey complete: {evaluation_count} successful, {failed_count} failed"
        )

        self._save_results(self.results, output_path)

        return self.results

    async def _evaluate_single(
        self,
        persona: Dict[str, Any],
        content: Dict[str, Any],
        repetition: int,
        **kwargs: Any,
    ) -> SurveyResult:
        """
        Perform single persona × content evaluation.

        Args:
            persona: Persona dictionary
            content: Content dictionary
            repetition: Repetition number
            **kwargs: Additional parameters for SSRRater.rate()

        Returns:
            SurveyResult object

        Raises:
            Exception: If rating fails
        """
        logger.debug(
            f"Evaluating: persona={persona.get('id')}, "
            f"content={content.get('id')}, rep={repetition}"
        )

        # Perform SSR rating
        rating = await self.ssr_rater.rate(persona, content, **kwargs)

        # Convert to SurveyResult
        result = SurveyResult.from_rating(
            persona=persona,
            content=content,
            repetition=repetition,
            rating=rating,
        )

        logger.debug(
            f"Evaluation complete: expected_rating={result.expected_rating:.3f}"
        )

        return result

    def _save_intermediate_results(self, output_dir: Path) -> None:
        """
        Save intermediate results (called periodically during survey).

        Args:
            output_dir: Directory to save results
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"intermediate_results_{timestamp}.json"
        filepath = output_dir / filename

        try:
            data = {
                "metadata": {
                    "timestamp": timestamp,
                    "total_personas": len(self.personas),
                    "total_contents": len(self.contents),
                    "repetitions": self.repetitions,
                    "results_count": len(self.results),
                },
                "results": [r.to_dict() for r in self.results],
            }

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            logger.info(f"Saved intermediate results: {len(self.results)} records to {filepath}")

        except Exception as e:
            logger.error(f"Failed to save intermediate results: {e}")

    def _save_results(
        self, results: List[SurveyResult], output_dir: Path
    ) -> None:
        """
        Save final results to CSV and JSON files.

        Args:
            results: List of SurveyResult objects
            output_dir: Directory to save results

        Raises:
            Exception: If saving fails
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save as JSON
        json_file = output_dir / f"survey_results_{timestamp}.json"
        self._save_json(results, json_file)

        # Save as CSV
        csv_file = output_dir / f"survey_results_{timestamp}.csv"
        self._save_csv(results, csv_file)

        # Save summary statistics
        summary_file = output_dir / f"survey_summary_{timestamp}.json"
        self._save_summary(results, summary_file)

        logger.info(f"Final results saved:")
        logger.info(f"  JSON: {json_file}")
        logger.info(f"  CSV: {csv_file}")
        logger.info(f"  Summary: {summary_file}")

    def _save_json(self, results: List[SurveyResult], filepath: Path) -> None:
        """Save results as JSON file."""
        data = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "total_personas": len(self.personas),
                "total_contents": len(self.contents),
                "repetitions": self.repetitions,
                "total_evaluations": len(results),
                "expected_evaluations": self.total_evaluations,
            },
            "results": [r.to_dict() for r in results],
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _save_csv(self, results: List[SurveyResult], filepath: Path) -> None:
        """Save results as CSV file (flattened format)."""
        # Convert to flat records
        records = []
        for r in results:
            record = {
                "timestamp": r.timestamp,
                "persona_id": r.persona_id,
                "persona_name": r.persona_name,
                "content_id": r.content_id,
                "content_title": r.content_title,
                "repetition": r.repetition,
                "expected_rating": r.expected_rating,
                "most_likely_rating": r.most_likely_rating,
                # Flatten probability distribution (list with 5 elements)
                "prob_1": r.probability_distribution[0],
                "prob_2": r.probability_distribution[1],
                "prob_3": r.probability_distribution[2],
                "prob_4": r.probability_distribution[3],
                "prob_5": r.probability_distribution[4],
                # Flatten similarities
                "sim_1": r.anchor_similarities.get(1, 0),
                "sim_2": r.anchor_similarities.get(2, 0),
                "sim_3": r.anchor_similarities.get(3, 0),
                "sim_4": r.anchor_similarities.get(4, 0),
                "sim_5": r.anchor_similarities.get(5, 0),
                # Text response (truncated for CSV)
                "text_response_preview": r.text_response[:200],
            }
            records.append(record)

        # Create DataFrame and save
        df = pd.DataFrame(records)
        df.to_csv(filepath, index=False, encoding="utf-8")

    def _save_summary(self, results: List[SurveyResult], filepath: Path) -> None:
        """Save summary statistics."""
        if not results:
            return

        # Calculate statistics
        expected_ratings = [r.expected_rating for r in results]
        most_likely_ratings = [r.most_likely_rating for r in results]

        summary = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "total_personas": len(self.personas),
                "total_contents": len(self.contents),
                "repetitions": self.repetitions,
                "total_evaluations": len(results),
            },
            "statistics": {
                "expected_rating": {
                    "mean": float(pd.Series(expected_ratings).mean()),
                    "std": float(pd.Series(expected_ratings).std()),
                    "min": float(pd.Series(expected_ratings).min()),
                    "max": float(pd.Series(expected_ratings).max()),
                    "median": float(pd.Series(expected_ratings).median()),
                },
                "most_likely_rating": {
                    "mode": int(pd.Series(most_likely_ratings).mode()[0]),
                    "distribution": pd.Series(most_likely_ratings).value_counts().to_dict(),
                },
            },
            "by_persona": self._calculate_persona_stats(results),
            "by_content": self._calculate_content_stats(results),
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    def _calculate_persona_stats(
        self, results: List[SurveyResult]
    ) -> Dict[str, Any]:
        """Calculate statistics grouped by persona."""
        df = pd.DataFrame([r.to_dict() for r in results])

        stats = {}
        for persona_id in df["persona_id"].unique():
            persona_results = df[df["persona_id"] == persona_id]
            stats[persona_id] = {
                "name": persona_results.iloc[0]["persona_name"],
                "count": len(persona_results),
                "mean_rating": float(persona_results["expected_rating"].mean()),
                "std_rating": float(persona_results["expected_rating"].std()),
            }

        return stats

    def _calculate_content_stats(
        self, results: List[SurveyResult]
    ) -> Dict[str, Any]:
        """Calculate statistics grouped by content."""
        df = pd.DataFrame([r.to_dict() for r in results])

        stats = {}
        for content_id in df["content_id"].unique():
            content_results = df[df["content_id"] == content_id]
            stats[content_id] = {
                "title": content_results.iloc[0]["content_title"],
                "count": len(content_results),
                "mean_rating": float(content_results["expected_rating"].mean()),
                "std_rating": float(content_results["expected_rating"].std()),
            }

        return stats


# Example usage
async def main():
    """Example usage of SurveySimulator."""
    from src.config import load_config, load_personas, load_content

    # Load configuration
    config = load_config()

    # Initialize OpenAI client
    client = OpenAIClient(
        api_key=config.openai_api_key,
        llm_model=config.llm_model,
        embedding_model=config.embedding_model,
    )

    # Initialize SSR Rater
    rater = SSRRater(client, temperature=1.0, cache_anchors=True)

    try:
        # Load personas and content
        personas = load_personas("data/personas.json")
        contents = load_content("data/content.json")

        # For testing, use subset
        test_personas = personas[:2]  # First 2 personas
        test_contents = contents[:2]  # First 2 contents

        print(f"\nRunning survey simulation:")
        print(f"  Personas: {len(test_personas)}")
        print(f"  Contents: {len(test_contents)}")
        print(f"  Repetitions: 2")
        print(f"  Total evaluations: {len(test_personas) * len(test_contents) * 2}")

        # Initialize simulator
        simulator = SurveySimulator(
            ssr_rater=rater,
            personas=test_personas,
            contents=test_contents,
            repetitions=2,
        )

        # Run survey
        results = await simulator.run_survey(
            output_dir="data/results/test",
            save_frequency=2,
        )

        print(f"\nSurvey complete: {len(results)} results")

    finally:
        await client.close()


if __name__ == "__main__":
    # Configure logger
    logger.add(
        "survey_simulator.log",
        rotation="10 MB",
        retention="7 days",
        level="INFO",
    )

    # Run example
    asyncio.run(main())

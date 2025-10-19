"""
Example: Running SSR Survey Simulation

This script demonstrates how to use the SurveySimulator to run
large-scale SSR surveys across persona × content combinations.

Usage:
    python examples/run_survey.py
    python examples/run_survey.py --personas 5 --contents 3 --reps 2
"""

import asyncio
import argparse
from pathlib import Path
from loguru import logger

from src.config import load_config, load_personas, load_content
from src.llm.openai_client import OpenAIClient
from src.ssr.rater import SSRRater
from src.survey.simulator import SurveySimulator


async def run_full_survey(
    personas_limit: int = None,
    contents_limit: int = None,
    repetitions: int = 3,
):
    """
    Run a full SSR survey simulation.

    Args:
        personas_limit: Max number of personas to use (None = all)
        contents_limit: Max number of contents to use (None = all)
        repetitions: Number of repetitions per combination
    """
    # Load configuration
    config = load_config()
    logger.info(f"Configuration loaded: {config.llm_model}")

    # Initialize OpenAI client
    client = OpenAIClient(
        api_key=config.openai_api_key,
        llm_model=config.llm_model,
        embedding_model=config.embedding_model,
    )

    # Initialize SSR Rater
    rater = SSRRater(
        client=client,
        temperature=1.0,
        cache_anchors=True,
    )

    try:
        # Load personas and content
        personas_path = config.data_dir / "personas.json"
        contents_path = config.data_dir / "content.json"

        logger.info(f"Loading personas from {personas_path}")
        personas = load_personas(personas_path)

        logger.info(f"Loading content from {contents_path}")
        contents = load_content(contents_path)

        # Apply limits if specified
        if personas_limit:
            personas = personas[:personas_limit]
            logger.info(f"Limited to {len(personas)} personas")

        if contents_limit:
            contents = contents[:contents_limit]
            logger.info(f"Limited to {len(contents)} contents")

        # Print survey plan
        total_evals = len(personas) * len(contents) * repetitions
        print("\n" + "=" * 70)
        print("SSR SURVEY SIMULATION")
        print("=" * 70)
        print(f"Personas:     {len(personas)}")
        print(f"Contents:     {len(contents)}")
        print(f"Repetitions:  {repetitions}")
        print(f"Total Evals:  {total_evals}")
        print(f"Output Dir:   {config.results_dir}")
        print("=" * 70 + "\n")

        # Confirm before starting
        if total_evals > 50:
            response = input(f"This will make ~{total_evals * 2} API calls. Continue? (yes/no): ")
            if response.lower() != 'yes':
                print("Survey cancelled.")
                return

        # Initialize simulator
        simulator = SurveySimulator(
            ssr_rater=rater,
            personas=personas,
            contents=contents,
            repetitions=repetitions,
        )

        # Run survey
        results = await simulator.run_survey(
            output_dir=config.results_dir,
            save_frequency=5,  # Save every 5 evaluations
        )

        # Print summary
        print("\n" + "=" * 70)
        print("SURVEY COMPLETE")
        print("=" * 70)
        print(f"Total evaluations: {len(results)}")
        print(f"Results saved to: {config.results_dir}")

        if results:
            avg_rating = sum(r.expected_rating for r in results) / len(results)
            print(f"Average expected rating: {avg_rating:.3f}")

        print("=" * 70 + "\n")

    finally:
        await client.close()


async def run_test_survey():
    """Run a small test survey (2×2×2 = 8 evaluations)."""
    print("\n" + "=" * 70)
    print("RUNNING TEST SURVEY (2 personas × 2 contents × 2 reps)")
    print("=" * 70 + "\n")

    await run_full_survey(
        personas_limit=2,
        contents_limit=2,
        repetitions=2,
    )


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="Run SSR survey simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run test survey (2×2×2)
  python examples/run_survey.py --test

  # Run with custom limits
  python examples/run_survey.py --personas 5 --contents 3 --reps 2

  # Run full survey (all personas and contents)
  python examples/run_survey.py --full
        """
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Run small test survey (2×2×2 = 8 evaluations)"
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full survey with all personas and contents"
    )

    parser.add_argument(
        "--personas",
        type=int,
        default=None,
        help="Number of personas to use (default: all)"
    )

    parser.add_argument(
        "--contents",
        type=int,
        default=None,
        help="Number of contents to use (default: all)"
    )

    parser.add_argument(
        "--reps",
        type=int,
        default=3,
        help="Number of repetitions per combination (default: 3)"
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)"
    )

    args = parser.parse_args()

    # Configure logger
    logger.remove()  # Remove default handler
    logger.add(
        "logs/survey_{time}.log",
        rotation="100 MB",
        retention="30 days",
        level=args.log_level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
    )
    logger.add(
        lambda msg: print(msg, end=""),
        level=args.log_level,
        format="{time:HH:mm:ss} | {level: <8} | {message}"
    )

    # Run appropriate survey
    if args.test:
        asyncio.run(run_test_survey())
    elif args.full:
        asyncio.run(run_full_survey(
            personas_limit=None,
            contents_limit=None,
            repetitions=args.reps,
        ))
    else:
        asyncio.run(run_full_survey(
            personas_limit=args.personas,
            contents_limit=args.contents,
            repetitions=args.reps,
        ))


if __name__ == "__main__":
    main()

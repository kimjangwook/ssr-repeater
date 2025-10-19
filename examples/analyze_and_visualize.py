"""
Advanced Analysis and Visualization Script

Performs additional statistical analysis and creates visualizations:
1. Test-Retest correlation (Pearson's r, ICC)
2. Persona-Content heatmap
3. Rating distribution plots
4. Box plots by persona and content
5. Reliability analysis
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Set matplotlib style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class AdvancedAnalyzer:
    """Advanced statistical analysis and visualization for SSR survey results."""

    def __init__(self, results_file: str, output_dir: str = "data/visualizations"):
        """
        Initialize analyzer.

        Args:
            results_file: Path to survey_results_*.json file
            output_dir: Directory to save visualizations
        """
        self.results_file = Path(results_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load data
        with open(self.results_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.metadata = data['metadata']
        self.results_df = pd.DataFrame(data['results'])

        print(f"Loaded {len(self.results_df)} evaluations")
        print(f"Personas: {self.metadata['total_personas']}")
        print(f"Contents: {self.metadata['total_contents']}")
        print(f"Repetitions: {self.metadata['repetitions']}")

    def calculate_test_retest_reliability(self) -> dict:
        """
        Calculate Test-Retest reliability metrics.

        Returns:
            Dictionary with reliability metrics (Pearson's r, ICC)
        """
        print("\n=== Test-Retest Reliability Analysis ===")

        # Create pivot table: rows = persona×content, columns = repetition
        pivot = self.results_df.pivot_table(
            values='expected_rating',
            index=['persona_id', 'content_id'],
            columns='repetition',
            aggfunc='mean'
        )

        # Calculate Pearson correlation between repetitions
        correlations = {}
        for i in range(1, self.metadata['repetitions']):
            for j in range(i + 1, self.metadata['repetitions'] + 1):
                r, p = stats.pearsonr(pivot[i], pivot[j])
                correlations[f'rep{i}_vs_rep{j}'] = {
                    'pearson_r': r,
                    'p_value': p
                }
                print(f"Pearson r (Rep {i} vs Rep {j}): {r:.4f} (p={p:.4e})")

        # Calculate ICC (Intraclass Correlation Coefficient)
        # Using ICC(2,k) - two-way random effects, average measures
        icc = self._calculate_icc(pivot)
        print(f"\nICC(2,k): {icc:.4f}")

        reliability_metrics = {
            'correlations': correlations,
            'icc': icc,
            'interpretation': self._interpret_icc(icc)
        }

        return reliability_metrics

    def _calculate_icc(self, pivot_df: pd.DataFrame) -> float:
        """Calculate ICC(2,k) - two-way random effects, average measures."""
        # Convert to long format for ICC calculation
        n_subjects = len(pivot_df)
        k_raters = len(pivot_df.columns)

        # Calculate means
        subject_means = pivot_df.mean(axis=1)
        rater_means = pivot_df.mean(axis=0)
        grand_mean = pivot_df.values.mean()

        # Calculate sum of squares
        ss_subjects = k_raters * np.sum((subject_means - grand_mean) ** 2)
        ss_raters = n_subjects * np.sum((rater_means - grand_mean) ** 2)
        ss_residual = np.sum((pivot_df.values - subject_means.values[:, np.newaxis] -
                              rater_means.values + grand_mean) ** 2)

        # Calculate mean squares
        ms_subjects = ss_subjects / (n_subjects - 1)
        ms_raters = ss_raters / (k_raters - 1)
        ms_residual = ss_residual / ((n_subjects - 1) * (k_raters - 1))

        # ICC(2,k) formula
        icc = (ms_subjects - ms_residual) / ms_subjects

        return icc

    def _interpret_icc(self, icc: float) -> str:
        """Interpret ICC value."""
        if icc < 0.5:
            return "Poor reliability"
        elif icc < 0.75:
            return "Moderate reliability"
        elif icc < 0.9:
            return "Good reliability"
        else:
            return "Excellent reliability"

    def create_heatmap(self, metric: str = 'expected_rating') -> None:
        """
        Create persona-content heatmap.

        Args:
            metric: Metric to visualize ('expected_rating' or 'most_likely_rating')
        """
        print(f"\n=== Creating Heatmap ({metric}) ===")

        # Create pivot table
        pivot = self.results_df.pivot_table(
            values=metric,
            index='persona_name',
            columns='content_title',
            aggfunc='mean'
        )

        # Create figure
        fig, ax = plt.subplots(figsize=(14, 10))

        # Create heatmap
        sns.heatmap(
            pivot,
            annot=True,
            fmt='.3f',
            cmap='YlOrRd',
            cbar_kws={'label': f'Average {metric.replace("_", " ").title()}'},
            ax=ax,
            linewidths=0.5,
            vmin=3.0,
            vmax=3.15
        )

        ax.set_title(
            f'Persona × Content Heatmap: {metric.replace("_", " ").title()}',
            fontsize=16,
            fontweight='bold',
            pad=20
        )
        ax.set_xlabel('Content', fontsize=12, fontweight='bold')
        ax.set_ylabel('Persona', fontsize=12, fontweight='bold')

        # Rotate labels for better readability
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        plt.tight_layout()

        # Save
        output_file = self.output_dir / f'heatmap_{metric}.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_file}")

        plt.close()

    def create_distribution_plot(self) -> None:
        """Create rating distribution plots."""
        print("\n=== Creating Distribution Plots ===")

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Overall distribution
        ax = axes[0, 0]
        ax.hist(
            self.results_df['expected_rating'],
            bins=30,
            color='skyblue',
            edgecolor='black',
            alpha=0.7
        )
        ax.axvline(
            self.results_df['expected_rating'].mean(),
            color='red',
            linestyle='--',
            linewidth=2,
            label=f"Mean: {self.results_df['expected_rating'].mean():.3f}"
        )
        ax.set_xlabel('Expected Rating', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title('Overall Rating Distribution', fontsize=13, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. Distribution by content
        ax = axes[0, 1]
        for content in self.results_df['content_title'].unique():
            content_data = self.results_df[
                self.results_df['content_title'] == content
            ]['expected_rating']
            ax.hist(
                content_data,
                bins=15,
                alpha=0.5,
                label=content[:30] + '...' if len(content) > 30 else content
            )
        ax.set_xlabel('Expected Rating', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title('Rating Distribution by Content', fontsize=13, fontweight='bold')
        ax.legend(fontsize=8, loc='upper left')
        ax.grid(True, alpha=0.3)

        # 3. Most likely rating distribution
        ax = axes[1, 0]
        most_likely_counts = self.results_df['most_likely_rating'].value_counts().sort_index()
        ax.bar(
            most_likely_counts.index,
            most_likely_counts.values,
            color='coral',
            edgecolor='black',
            alpha=0.7
        )
        ax.set_xlabel('Most Likely Rating', fontsize=11, fontweight='bold')
        ax.set_ylabel('Count', fontsize=11, fontweight='bold')
        ax.set_title('Most Likely Rating Distribution', fontsize=13, fontweight='bold')
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.grid(True, alpha=0.3, axis='y')

        # Add percentages
        total = most_likely_counts.sum()
        for i, (rating, count) in enumerate(most_likely_counts.items()):
            percentage = (count / total) * 100
            ax.text(
                rating, count, f'{percentage:.1f}%',
                ha='center', va='bottom', fontweight='bold'
            )

        # 4. Standard deviation by persona
        ax = axes[1, 1]
        persona_std = self.results_df.groupby('persona_name')['expected_rating'].std().sort_values()
        ax.barh(
            range(len(persona_std)),
            persona_std.values,
            color='lightgreen',
            edgecolor='black',
            alpha=0.7
        )
        ax.set_yticks(range(len(persona_std)))
        ax.set_yticklabels(persona_std.index, fontsize=9)
        ax.set_xlabel('Standard Deviation', fontsize=11, fontweight='bold')
        ax.set_title('Test-Retest Consistency by Persona', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        plt.suptitle(
            'SSR Survey: Rating Distribution Analysis',
            fontsize=16,
            fontweight='bold',
            y=0.995
        )
        plt.tight_layout()

        # Save
        output_file = self.output_dir / 'distribution_analysis.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_file}")

        plt.close()

    def create_boxplots(self) -> None:
        """Create box plots for personas and contents."""
        print("\n=== Creating Box Plots ===")

        fig, axes = plt.subplots(1, 2, figsize=(18, 8))

        # 1. Box plot by content
        ax = axes[0]
        content_order = (
            self.results_df.groupby('content_title')['expected_rating']
            .mean()
            .sort_values(ascending=False)
            .index
        )

        sns.boxplot(
            data=self.results_df,
            y='content_title',
            x='expected_rating',
            order=content_order,
            palette='Set2',
            ax=ax
        )

        ax.set_xlabel('Expected Rating', fontsize=12, fontweight='bold')
        ax.set_ylabel('Content', fontsize=12, fontweight='bold')
        ax.set_title('Rating Distribution by Content', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        # Wrap long labels
        labels = [label.get_text() for label in ax.get_yticklabels()]
        wrapped_labels = ['\n'.join([label[i:i+40] for i in range(0, len(label), 40)])
                         for label in labels]
        ax.set_yticklabels(wrapped_labels, fontsize=9)

        # 2. Box plot by persona (top 10 and bottom 5)
        ax = axes[1]
        persona_means = (
            self.results_df.groupby('persona_name')['expected_rating']
            .mean()
            .sort_values(ascending=False)
        )

        # Select top 10 and bottom 5
        selected_personas = list(persona_means.head(10).index) + list(persona_means.tail(5).index)
        filtered_df = self.results_df[self.results_df['persona_name'].isin(selected_personas)]

        sns.boxplot(
            data=filtered_df,
            y='persona_name',
            x='expected_rating',
            order=selected_personas,
            palette='Set3',
            ax=ax
        )

        ax.set_xlabel('Expected Rating', fontsize=12, fontweight='bold')
        ax.set_ylabel('Persona (Top 10 + Bottom 5)', fontsize=12, fontweight='bold')
        ax.set_title('Rating Distribution by Persona', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        plt.suptitle(
            'SSR Survey: Box Plot Analysis',
            fontsize=16,
            fontweight='bold',
            y=0.995
        )
        plt.tight_layout()

        # Save
        output_file = self.output_dir / 'boxplot_analysis.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_file}")

        plt.close()

    def create_correlation_matrix(self) -> None:
        """Create correlation matrix for repetitions."""
        print("\n=== Creating Correlation Matrix ===")

        # Pivot to get repetitions as columns
        pivot = self.results_df.pivot_table(
            values='expected_rating',
            index=['persona_id', 'content_id'],
            columns='repetition',
            aggfunc='mean'
        )

        # Rename columns
        pivot.columns = [f'Rep {i}' for i in pivot.columns]

        # Calculate correlation matrix
        corr_matrix = pivot.corr()

        # Create figure
        fig, ax = plt.subplots(figsize=(8, 7))

        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt='.4f',
            cmap='coolwarm',
            vmin=0.9,
            vmax=1.0,
            cbar_kws={'label': "Pearson's r"},
            ax=ax,
            square=True,
            linewidths=1
        )

        ax.set_title(
            "Test-Retest Correlation Matrix\n(Pearson's r between repetitions)",
            fontsize=14,
            fontweight='bold',
            pad=20
        )

        plt.tight_layout()

        # Save
        output_file = self.output_dir / 'correlation_matrix.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_file}")

        plt.close()

    def create_summary_report(self, reliability_metrics: dict) -> None:
        """Create and save summary report with all metrics."""
        print("\n=== Creating Summary Report ===")

        report = {
            'timestamp': datetime.now().isoformat(),
            'metadata': self.metadata,
            'reliability_analysis': {
                'test_retest_correlations': reliability_metrics['correlations'],
                'icc': reliability_metrics['icc'],
                'interpretation': reliability_metrics['interpretation']
            },
            'descriptive_statistics': {
                'overall': {
                    'mean': float(self.results_df['expected_rating'].mean()),
                    'std': float(self.results_df['expected_rating'].std()),
                    'min': float(self.results_df['expected_rating'].min()),
                    'max': float(self.results_df['expected_rating'].max()),
                    'median': float(self.results_df['expected_rating'].median())
                },
                'by_persona': self._get_persona_stats(),
                'by_content': self._get_content_stats()
            },
            'visualizations_generated': [
                'heatmap_expected_rating.png',
                'distribution_analysis.png',
                'boxplot_analysis.png',
                'correlation_matrix.png'
            ]
        }

        # Save JSON report
        output_file = self.output_dir / 'advanced_analysis_report.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"Saved: {output_file}")

        return report

    def _get_persona_stats(self) -> dict:
        """Get statistics by persona."""
        stats = {}
        for persona in self.results_df['persona_name'].unique():
            persona_data = self.results_df[
                self.results_df['persona_name'] == persona
            ]['expected_rating']

            stats[persona] = {
                'mean': float(persona_data.mean()),
                'std': float(persona_data.std()),
                'count': int(len(persona_data))
            }

        return stats

    def _get_content_stats(self) -> dict:
        """Get statistics by content."""
        stats = {}
        for content in self.results_df['content_title'].unique():
            content_data = self.results_df[
                self.results_df['content_title'] == content
            ]['expected_rating']

            stats[content] = {
                'mean': float(content_data.mean()),
                'std': float(content_data.std()),
                'count': int(len(content_data))
            }

        return stats

    def run_all_analyses(self) -> dict:
        """Run all analyses and create all visualizations."""
        print("\n" + "="*60)
        print("ADVANCED SSR ANALYSIS AND VISUALIZATION")
        print("="*60)

        # 1. Calculate reliability
        reliability_metrics = self.calculate_test_retest_reliability()

        # 2. Create visualizations
        self.create_heatmap('expected_rating')
        self.create_distribution_plot()
        self.create_boxplots()
        self.create_correlation_matrix()

        # 3. Create summary report
        report = self.create_summary_report(reliability_metrics)

        print("\n" + "="*60)
        print("ANALYSIS COMPLETE!")
        print("="*60)
        print(f"\nVisualizations saved to: {self.output_dir}")
        print(f"Summary report: {self.output_dir / 'advanced_analysis_report.json'}")

        return report


def main():
    """Main execution function."""
    # Find latest survey results file
    results_dir = Path("data/results")
    results_files = list(results_dir.glob("survey_results_*.json"))

    if not results_files:
        print("Error: No survey results found!")
        print(f"Expected files in: {results_dir}")
        return

    # Use the latest file
    latest_file = max(results_files, key=lambda p: p.stat().st_mtime)
    print(f"Using results file: {latest_file}")

    # Create analyzer
    analyzer = AdvancedAnalyzer(
        results_file=str(latest_file),
        output_dir="data/visualizations"
    )

    # Run all analyses
    report = analyzer.run_all_analyses()

    # Print key findings
    print("\n" + "="*60)
    print("KEY FINDINGS")
    print("="*60)
    print(f"\n✓ ICC (Reliability): {report['reliability_analysis']['icc']:.4f}")
    print(f"  → {report['reliability_analysis']['interpretation']}")
    print(f"\n✓ Overall Mean Rating: {report['descriptive_statistics']['overall']['mean']:.3f}")
    print(f"✓ Standard Deviation: {report['descriptive_statistics']['overall']['std']:.3f}")
    print(f"\n✓ Generated {len(report['visualizations_generated'])} visualizations")


if __name__ == "__main__":
    main()

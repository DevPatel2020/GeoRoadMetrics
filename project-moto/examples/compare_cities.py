"""
Example: Compare Road Coverage Across Multiple Cities
Demonstrates comparative analysis capabilities
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from road_analyzer import RoadAnalyzer
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)


def analyze_city(city_name: str, output_base: str = "outputs/comparison") -> dict:
    """
    Analyze a single city and return results
    
    Args:
        city_name: Name of the city to analyze
        output_base: Base directory for outputs
        
    Returns:
        Dictionary containing analysis results
    """
    print(f"\n{'='*60}")
    print(f"Analyzing: {city_name}")
    print(f"{'='*60}")
    
    # Create safe directory name
    safe_name = city_name.replace(',', '').replace(' ', '_').lower()
    output_dir = f"{output_base}/{safe_name}"
    
    try:
        # Create analyzer
        analyzer = RoadAnalyzer(
            place_name=city_name,
            output_dir=output_dir
        )
        
        # Run analysis
        results = analyzer.run_complete_analysis()
        
        # Add city name to results
        results['city_name'] = city_name
        
        return results
        
    except Exception as e:
        print(f"Error analyzing {city_name}: {e}")
        return None


def compare_cities(cities: list, output_dir: str = "outputs/comparison"):
    """
    Compare road coverage across multiple cities
    
    Args:
        cities: List of city names to compare
        output_dir: Directory for comparison outputs
    """
    print("\n" + "="*60)
    print("MULTI-CITY ROAD COVERAGE COMPARISON")
    print("="*60)
    
    # Analyze each city
    results_list = []
    for city in cities:
        result = analyze_city(city, output_dir)
        if result:
            results_list.append(result)
    
    if not results_list:
        print("No successful analyses to compare")
        return
    
    # Create comparison DataFrame
    comparison_data = []
    for result in results_list:
        comparison_data.append({
            'City': result['city_name'],
            'Road Area (km²)': result['total_area_km2'],
            'Region Area (km²)': result.get('region_area_km2', None),
            'Coverage (%)': result.get('coverage_percentage', None),
            'Road Length (km)': result.get('total_road_length_km', None),
            'Road Density (km/km²)': result.get('road_density_km_per_km2', None),
            'Avg Width (m)': result['avg_width'],
            'Road Count': result['road_count'],
        })
    
    df = pd.DataFrame(comparison_data)
    
    # Save comparison table
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    csv_path = output_path / 'city_comparison.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nSaved comparison table to {csv_path}")
    
    # Print comparison table
    print("\n" + "="*60)
    print("COMPARISON RESULTS")
    print("="*60)
    print(df.to_string(index=False))
    print("="*60)
    
    # Create comparison visualizations
    create_comparison_charts(df, output_path)
    
    return df


def create_comparison_charts(df: pd.DataFrame, output_dir: Path):
    """
    Create comparison charts
    
    Args:
        df: DataFrame with comparison data
        output_dir: Directory to save charts
    """
    print("\nGenerating comparison charts...")
    
    # 1. Road Coverage Comparison
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Coverage percentage
    if 'Coverage (%)' in df.columns and df['Coverage (%)'].notna().any():
        ax1 = axes[0, 0]
        df.plot(x='City', y='Coverage (%)', kind='bar', ax=ax1, color='steelblue', legend=False)
        ax1.set_title('Road Coverage Percentage', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Coverage (%)')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for i, v in enumerate(df['Coverage (%)']):
            if pd.notna(v):
                ax1.text(i, v + 0.1, f'{v:.2f}%', ha='center', va='bottom')
    
    # Total road area
    ax2 = axes[0, 1]
    df.plot(x='City', y='Road Area (km²)', kind='bar', ax=ax2, color='coral', legend=False)
    ax2.set_title('Total Road Surface Area', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Area (km²)')
    ax2.tick_params(axis='x', rotation=45)
    
    # Road density
    if 'Road Density (km/km²)' in df.columns and df['Road Density (km/km²)'].notna().any():
        ax3 = axes[1, 0]
        df.plot(x='City', y='Road Density (km/km²)', kind='bar', ax=ax3, color='green', legend=False)
        ax3.set_title('Road Network Density', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Density (km/km²)')
        ax3.tick_params(axis='x', rotation=45)
    
    # Average road width
    ax4 = axes[1, 1]
    df.plot(x='City', y='Avg Width (m)', kind='bar', ax=ax4, color='purple', legend=False)
    ax4.set_title('Average Road Width', fontsize=14, fontweight='bold')
    ax4.set_ylabel('Width (m)')
    ax4.tick_params(axis='x', rotation=45)
    
    plt.suptitle('Multi-City Road Coverage Comparison', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    chart_path = output_dir / 'comparison_charts.png'
    plt.savefig(chart_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved comparison charts to {chart_path}")
    
    plt.close()
    
    # 2. Scatter plot: Coverage vs Density
    if 'Coverage (%)' in df.columns and 'Road Density (km/km²)' in df.columns:
        fig, ax = plt.subplots(figsize=(10, 8))
        
        valid_data = df.dropna(subset=['Coverage (%)', 'Road Density (km/km²)'])
        
        ax.scatter(valid_data['Coverage (%)'], valid_data['Road Density (km/km²)'], 
                  s=200, alpha=0.6, c=range(len(valid_data)), cmap='viridis')
        
        # Add city labels
        for idx, row in valid_data.iterrows():
            ax.annotate(row['City'], 
                       (row['Coverage (%)'], row['Road Density (km/km²)']),
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=10, fontweight='bold')
        
        ax.set_xlabel('Road Coverage (%)', fontsize=12)
        ax.set_ylabel('Road Density (km/km²)', fontsize=12)
        ax.set_title('Road Coverage vs Network Density', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        scatter_path = output_dir / 'coverage_vs_density.png'
        plt.savefig(scatter_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved scatter plot to {scatter_path}")
        
        plt.close()


def main():
    """Main comparison example"""
    
    # Define cities to compare
    cities = [
        "Manhattan, New York, USA",
        "San Francisco, California, USA",
        "Boston, Massachusetts, USA",
        # Add more cities as needed
        # "Chicago, Illinois, USA",
        # "Seattle, Washington, USA",
    ]
    
    # Run comparison
    comparison_df = compare_cities(cities)
    
    print("\n" + "="*60)
    print("COMPARISON COMPLETE!")
    print("Check outputs/comparison/ for detailed results")
    print("="*60)


if __name__ == '__main__':
    main()

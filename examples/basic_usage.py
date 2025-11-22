"""
Example: Basic Road Surface Analysis
Demonstrates basic usage of Project Moto
"""

from road_analyzer import RoadAnalyzer

def example_city_analysis():
    """Example: Analyze a city by name"""
    print("Example 1: Analyzing Manhattan, New York")
    print("-" * 60)
    
    # Create analyzer for Manhattan
    analyzer = RoadAnalyzer(
        place_name="Manhattan, New York, USA",
        output_dir="outputs/manhattan"
    )
    
    # Run complete analysis
    results = analyzer.run_complete_analysis()
    
    print("\nAnalysis complete!")
    print(f"Total road area: {results['total_area_km2']:.2f} km²")
    print(f"Road coverage: {results.get('coverage_percentage', 'N/A')}%")
    

def example_bbox_analysis():
    """Example: Analyze using bounding box"""
    print("\nExample 2: Analyzing area using bounding box")
    print("-" * 60)
    
    # Downtown San Francisco bounding box
    # (north, south, east, west)
    analyzer = RoadAnalyzer(
        bbox=(37.8, 37.75, -122.38, -122.43),
        output_dir="outputs/sf_downtown"
    )
    
    # Run complete analysis
    results = analyzer.run_complete_analysis()
    
    print("\nAnalysis complete!")
    print(f"Total road area: {results['total_area_km2']:.2f} km²")


def example_point_analysis():
    """Example: Analyze area around a point"""
    print("\nExample 3: Analyzing area around a point")
    print("-" * 60)
    
    # Times Square, NYC - 2km radius
    # (latitude, longitude, distance_in_meters)
    analyzer = RoadAnalyzer(
        point=(40.7589, -73.9851, 2000),
        output_dir="outputs/times_square"
    )
    
    # Run complete analysis
    results = analyzer.run_complete_analysis()
    
    print("\nAnalysis complete!")
    print(f"Total road area: {results['total_area_km2']:.2f} km²")


def example_step_by_step():
    """Example: Run analysis step by step"""
    print("\nExample 4: Step-by-step analysis")
    print("-" * 60)
    
    # Create analyzer
    analyzer = RoadAnalyzer(
        place_name="Cambridge, Massachusetts, USA",
        output_dir="outputs/cambridge"
    )
    
    # Step 1: Download roads
    print("\nStep 1: Downloading road data...")
    roads = analyzer.download_roads()
    print(f"Downloaded {len(roads)} road segments")
    
    # Step 2: Process geometry
    print("\nStep 2: Processing geometry...")
    polygons = analyzer.process_geometry()
    print(f"Created {len(polygons)} road polygons")
    
    # Step 3: Calculate statistics
    print("\nStep 3: Calculating statistics...")
    results = analyzer.calculate_statistics()
    
    # Step 4: Generate visualizations
    print("\nStep 4: Generating visualizations...")
    analyzer.generate_visualizations()
    
    print("\nAll steps complete!")
    return results


def example_custom_analysis():
    """Example: Custom analysis with direct access to data"""
    print("\nExample 5: Custom analysis")
    print("-" * 60)
    
    analyzer = RoadAnalyzer(
        place_name="Berkeley, California, USA",
        output_dir="outputs/berkeley"
    )
    
    # Download and process
    analyzer.download_roads()
    analyzer.process_geometry()
    
    # Access the data directly for custom analysis
    roads = analyzer.roads_polygons
    
    # Custom analysis: Find widest roads
    widest_roads = roads.nlargest(10, 'estimated_width')[['highway', 'estimated_width', 'area_m2']]
    print("\nTop 10 widest roads:")
    print(widest_roads)
    
    # Custom analysis: Compare residential vs major roads
    if 'highway' in roads.columns:
        residential_area = roads[roads['highway'] == 'residential']['area_m2'].sum()
        motorway_area = roads[roads['highway'].str.contains('motorway', na=False)]['area_m2'].sum()
        
        print(f"\nResidential roads area: {residential_area/1_000_000:.2f} km²")
        print(f"Motorway area: {motorway_area/1_000_000:.2f} km²")
    
    # Continue with standard analysis
    analyzer.calculate_statistics()
    analyzer.generate_visualizations()


if __name__ == '__main__':
    # Run the example you want to test
    # Uncomment one of the following:
    
    example_city_analysis()
    # example_bbox_analysis()
    # example_point_analysis()
    # example_step_by_step()
    # example_custom_analysis()

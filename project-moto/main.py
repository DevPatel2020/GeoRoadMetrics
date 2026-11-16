"""
Project Moto - Command Line Interface
Main entry point for road surface area analysis
"""

import argparse
import sys
import logging
from pathlib import Path

from road_analyzer import RoadAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Project Moto: Quantify road surface area from OpenStreetMap data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a city by name
  python main.py --place "San Francisco, California, USA"
  
  # Analyze using bounding box (north,south,east,west)
  python main.py --bbox 37.8,-122.5,37.7,-122.4
  
  # Analyze area around a point (lat,lon,distance_m)
  python main.py --point 40.7589,-73.9851,5000
  
  # Specify output directory
  python main.py --place "Tokyo, Japan" --output results/tokyo
  
  # Run only specific steps
  python main.py --place "Paris, France" --download-only
        """
    )
    
    # Location arguments (mutually exclusive)
    location_group = parser.add_mutually_exclusive_group(required=True)
    location_group.add_argument(
        '--place',
        type=str,
        help='Name of place to analyze (e.g., "Manhattan, New York, USA")'
    )
    location_group.add_argument(
        '--bbox',
        type=str,
        help='Bounding box as "north,south,east,west" (e.g., "37.8,-122.5,37.7,-122.4")'
    )
    location_group.add_argument(
        '--point',
        type=str,
        help='Point and radius as "lat,lon,distance_m" (e.g., "40.7589,-73.9851,5000")'
    )
    
    # Output options
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='outputs',
        help='Output directory for results (default: outputs)'
    )
    
    # Network type
    parser.add_argument(
        '--network-type',
        type=str,
        choices=['all', 'drive', 'walk', 'bike'],
        default='all',
        help='Type of road network to download (default: all)'
    )
    
    # Workflow control
    parser.add_argument(
        '--download-only',
        action='store_true',
        help='Only download data, do not process or visualize'
    )
    parser.add_argument(
        '--no-viz',
        action='store_true',
        help='Skip visualization generation'
    )
    
    return parser.parse_args()


def main():
    """Main entry point"""
    args = parse_arguments()
    
    try:
        # Parse location
        place_name = None
        bbox = None
        point = None
        
        if args.place:
            place_name = args.place
            logger.info(f"Analyzing place: {place_name}")
        elif args.bbox:
            bbox_parts = [float(x.strip()) for x in args.bbox.split(',')]
            if len(bbox_parts) != 4:
                raise ValueError("Bounding box must have 4 values: north,south,east,west")
            bbox = tuple(bbox_parts)
            logger.info(f"Analyzing bounding box: {bbox}")
        elif args.point:
            point_parts = [float(x.strip()) for x in args.point.split(',')]
            if len(point_parts) != 3:
                raise ValueError("Point must have 3 values: lat,lon,distance_m")
            point = tuple(point_parts)
            logger.info(f"Analyzing point: {point}")
        
        # Create analyzer
        analyzer = RoadAnalyzer(
            place_name=place_name,
            bbox=bbox,
            point=point,
            output_dir=args.output
        )
        
        # Run analysis
        if args.download_only:
            # Only download
            analyzer.download_roads(network_type=args.network_type)
            logger.info("Download complete. Exiting.")
        else:
            # Full analysis
            results = analyzer.run_complete_analysis()
            
            if args.no_viz:
                logger.info("Skipping visualizations as requested")
            
            # Print final summary
            print("\n" + "=" * 70)
            print("FINAL RESULTS")
            print("=" * 70)
            print(f"Total Road Surface Area: {results['total_area_km2']:.2f} km²")
            if 'coverage_percentage' in results:
                print(f"Coverage of Total Area: {results['coverage_percentage']:.2f}%")
            print(f"Output Directory: {Path(args.output).absolute()}")
            print("=" * 70 + "\n")
        
        logger.info("Analysis completed successfully!")
        return 0
        
    except KeyboardInterrupt:
        logger.warning("\nAnalysis interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Error during analysis: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())

"""
Road Analyzer - Main Analysis Engine
Orchestrates the complete road surface area analysis workflow
"""

import geopandas as gpd
import pandas as pd
from typing import Optional, Dict, Tuple
import logging
from pathlib import Path

from osm_downloader import OSMDownloader
from road_geometry import RoadGeometry
from visualizer import Visualizer
from config import EXCLUDE_ROAD_TYPES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RoadAnalyzer:
    """Main class for road surface area analysis"""
    
    def __init__(self, 
                 place_name: Optional[str] = None,
                 bbox: Optional[Tuple[float, float, float, float]] = None,
                 point: Optional[Tuple[float, float, float]] = None,
                 output_dir: str = 'outputs'):
        """
        Initialize Road Analyzer
        
        Args:
            place_name: Name of place to analyze (e.g., "Manhattan, New York, USA")
            bbox: Bounding box as (north, south, east, west)
            point: Point and radius as (lat, lon, distance_m)
            output_dir: Directory for outputs
        """
        self.place_name = place_name
        self.bbox = bbox
        self.point = point
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Initialize components
        self.downloader = OSMDownloader()
        self.geometry_processor = RoadGeometry()
        self.visualizer = Visualizer(output_dir=output_dir)
        
        # Data storage
        self.roads_raw = None
        self.roads_with_widths = None
        self.roads_polygons = None
        self.boundary = None
        self.analysis_results = {}
        
    def download_roads(self, network_type: str = 'all') -> gpd.GeoDataFrame:
        """
        Download road network data
        
        Args:
            network_type: Type of network to download ('all', 'drive', 'walk', 'bike')
            
        Returns:
            GeoDataFrame containing road network
        """
        logger.info("=" * 60)
        logger.info("STEP 1: Downloading Road Data")
        logger.info("=" * 60)
        
        if self.place_name:
            self.roads_raw = self.downloader.download_by_place(self.place_name, network_type)
            self.boundary = self.downloader.get_place_boundary(self.place_name)
        elif self.bbox:
            north, south, east, west = self.bbox
            self.roads_raw = self.downloader.download_by_bbox(north, south, east, west, network_type)
        elif self.point:
            lat, lon, dist = self.point
            self.roads_raw = self.downloader.download_by_point(lat, lon, dist, network_type)
        else:
            raise ValueError("Must provide place_name, bbox, or point")
        
        # Filter out excluded road types
        if EXCLUDE_ROAD_TYPES:
            initial_count = len(self.roads_raw)
            self.roads_raw = self.roads_raw[~self.roads_raw['highway'].isin(EXCLUDE_ROAD_TYPES)]
            logger.info(f"Filtered out {initial_count - len(self.roads_raw)} excluded road segments")
        
        # Save raw data
        self.downloader.save_to_file(self.roads_raw, 
                                     str(self.output_dir / 'roads_raw.geojson'))
        
        return self.roads_raw
    
    def _normalize_highway_column(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Normalize highway column to handle lists/arrays
        
        Args:
            gdf: GeoDataFrame with highway column
            
        Returns:
            GeoDataFrame with normalized highway column
        """
        if 'highway' not in gdf.columns:
            return gdf
        
        gdf = gdf.copy()
        
        def normalize_highway(value):
            """Convert highway value to string"""
            if isinstance(value, (list, tuple)):
                # Take first element if it's a list
                return value[0] if len(value) > 0 else 'unknown'
            elif pd.isna(value):
                return 'unknown'
            else:
                return str(value)
        
        gdf['highway'] = gdf['highway'].apply(normalize_highway)
        return gdf
    
    def process_geometry(self) -> gpd.GeoDataFrame:
        """
        Process road geometry: estimate widths and create polygons
        
        Returns:
            GeoDataFrame containing road polygons with areas
        """
        logger.info("=" * 60)
        logger.info("STEP 2: Processing Road Geometry")
        logger.info("=" * 60)
        
        if self.roads_raw is None:
            raise ValueError("Must download roads first")
        
        # Normalize highway column to handle lists
        self.roads_raw = self._normalize_highway_column(self.roads_raw)
        
        # Add width estimates
        self.roads_with_widths = self.geometry_processor.add_width_estimates(self.roads_raw)
        
        # Create polygons
        self.roads_polygons = self.geometry_processor.create_road_polygons(self.roads_with_widths)
        
        # Calculate areas
        self.roads_polygons = self.geometry_processor.calculate_road_areas(self.roads_polygons)
        
        # Normalize highway column in polygons too
        self.roads_polygons = self._normalize_highway_column(self.roads_polygons)
        
        # Save processed data
        self.downloader.save_to_file(self.roads_polygons,
                                     str(self.output_dir / 'roads_polygons.geojson'))
        
        return self.roads_polygons
    
    def calculate_statistics(self) -> Dict:
        """
        Calculate comprehensive statistics about road surface area
        
        Returns:
            Dictionary containing analysis results
        """
        logger.info("=" * 60)
        logger.info("STEP 3: Calculating Statistics")
        logger.info("=" * 60)
        
        if self.roads_polygons is None:
            raise ValueError("Must process geometry first")
        
        results = {}
        
        # Basic counts
        results['road_count'] = len(self.roads_polygons)
        
        # Total area
        results['total_area_m2'] = self.roads_polygons['area_m2'].sum()
        results['total_area_km2'] = results['total_area_m2'] / 1_000_000
        
        # Area by road type
        if 'highway' in self.roads_polygons.columns:
            area_by_type = self.roads_polygons.groupby('highway')['area_m2'].sum().to_dict()
            results['area_by_type'] = area_by_type
        
        # Width statistics
        width_stats = self.geometry_processor.get_width_statistics(self.roads_polygons)
        results.update(width_stats)
        results['avg_width'] = width_stats['mean_width']
        
        # Coverage percentage (if boundary available)
        if self.boundary is not None:
            # Project boundary to UTM for accurate area calculation
            boundary_utm = self.geometry_processor._project_to_utm(self.boundary)
            total_region_area = boundary_utm.geometry.area.sum()
            results['region_area_m2'] = total_region_area
            results['region_area_km2'] = total_region_area / 1_000_000
            results['coverage_percentage'] = (results['total_area_m2'] / total_region_area) * 100
        
        # Road density (km of road per km² of area)
        if self.boundary is not None:
            total_road_length = self.roads_raw.geometry.length.sum()  # in degrees
            # Convert to meters by projecting
            roads_utm = self.geometry_processor._project_to_utm(self.roads_raw)
            total_road_length_m = roads_utm.geometry.length.sum()
            total_road_length_km = total_road_length_m / 1000
            results['total_road_length_km'] = total_road_length_km
            results['road_density_km_per_km2'] = total_road_length_km / results['region_area_km2']
        
        self.analysis_results = results
        
        # Print summary
        self._print_summary(results)
        
        # Save results to file
        self._save_results_to_file(results)
        
        return results
    
    def _print_summary(self, results: Dict):
        """Print analysis summary to console"""
        logger.info("\n" + "=" * 60)
        logger.info("ANALYSIS SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total Road Segments: {results['road_count']:,}")
        logger.info(f"Total Road Surface Area: {results['total_area_m2']:,.0f} m² ({results['total_area_km2']:.2f} km²)")
        
        if 'region_area_km2' in results:
            logger.info(f"Total Region Area: {results['region_area_km2']:.2f} km²")
            logger.info(f"Road Coverage: {results['coverage_percentage']:.2f}%")
        
        if 'total_road_length_km' in results:
            logger.info(f"Total Road Length: {results['total_road_length_km']:.2f} km")
            logger.info(f"Road Density: {results['road_density_km_per_km2']:.2f} km/km²")
        
        logger.info(f"Average Road Width: {results['avg_width']:.2f} m")
        logger.info(f"Width Range: {results['min_width']:.2f} - {results['max_width']:.2f} m")
        
        if 'area_by_type' in results:
            logger.info("\nTop 5 Road Types by Area:")
            sorted_types = sorted(results['area_by_type'].items(), 
                                 key=lambda x: x[1], reverse=True)[:5]
            for road_type, area in sorted_types:
                logger.info(f"  {road_type}: {area/1_000_000:.2f} km²")
        
        logger.info("=" * 60 + "\n")
    
    def _save_results_to_file(self, results: Dict):
        """Save results to JSON and CSV files"""
        import json
        
        # Save as JSON
        json_path = self.output_dir / 'analysis_results.json'
        with open(json_path, 'w') as f:
            # Convert to serializable format
            serializable_results = {}
            for key, value in results.items():
                if isinstance(value, (int, float, str)):
                    serializable_results[key] = value
                elif isinstance(value, dict):
                    serializable_results[key] = value
            json.dump(serializable_results, f, indent=2)
        logger.info(f"Saved results to {json_path}")
        
        # Save area by type as CSV if available
        if 'area_by_type' in results:
            df = pd.DataFrame([
                {'road_type': k, 'area_m2': v, 'area_km2': v/1_000_000}
                for k, v in results['area_by_type'].items()
            ]).sort_values('area_m2', ascending=False)
            
            csv_path = self.output_dir / 'area_by_type.csv'
            df.to_csv(csv_path, index=False)
            logger.info(f"Saved area breakdown to {csv_path}")
    
    def generate_visualizations(self):
        """Generate all visualizations"""
        logger.info("=" * 60)
        logger.info("STEP 4: Generating Visualizations")
        logger.info("=" * 60)
        
        if self.roads_polygons is None:
            raise ValueError("Must process geometry first")
        
        # 1. Road network map
        self.visualizer.plot_road_network(
            self.roads_raw,
            self.boundary,
            title=f'Road Network - {self.place_name or "Study Area"}',
            output_filename='road_network.png'
        )
        
        # 2. Road polygons map
        self.visualizer.plot_road_polygons(
            self.roads_polygons,
            self.boundary,
            color_by='highway',
            title=f'Road Surface Coverage - {self.place_name or "Study Area"}',
            output_filename='road_polygons.png'
        )
        
        # 3. Area by road type
        self.visualizer.plot_area_by_road_type(
            self.roads_polygons,
            title='Road Surface Area by Type',
            output_filename='area_by_type.png'
        )
        
        # 4. Width distribution
        self.visualizer.plot_width_distribution(
            self.roads_polygons,
            title='Road Width Distribution',
            output_filename='width_distribution.png'
        )
        
        # 5. Interactive map
        self.visualizer.create_interactive_map(
            self.roads_polygons,
            self.boundary,
            output_filename='interactive_map.html'
        )
        
        # 6. Summary dashboard
        self.visualizer.create_summary_dashboard(
            self.roads_polygons,
            self.analysis_results,
            output_filename='summary_dashboard.png'
        )
        
        logger.info("All visualizations generated successfully")
    
    def run_complete_analysis(self) -> Dict:
        """
        Run the complete analysis workflow
        
        Returns:
            Dictionary containing analysis results
        """
        logger.info("\n" + "=" * 60)
        logger.info("STARTING COMPLETE ROAD SURFACE ANALYSIS")
        logger.info("=" * 60 + "\n")
        
        # Step 1: Download data
        self.download_roads()
        
        # Step 2: Process geometry
        self.process_geometry()
        
        # Step 3: Calculate statistics
        results = self.calculate_statistics()
        
        # Step 4: Generate visualizations
        self.generate_visualizations()
        
        logger.info("\n" + "=" * 60)
        logger.info("ANALYSIS COMPLETE!")
        logger.info(f"All outputs saved to: {self.output_dir.absolute()}")
        logger.info("=" * 60 + "\n")
        
        return results

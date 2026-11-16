"""
Road Geometry Module
Handles road width estimation and polygon generation
"""

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Polygon
from typing import Dict, Optional
import logging
from config import ROAD_WIDTHS, DEFAULT_ROAD_WIDTH, LANE_WIDTH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RoadGeometry:
    """Handle road geometry operations including width estimation and buffering"""
    
    def __init__(self, road_widths: Optional[Dict[str, float]] = None):
        """
        Initialize road geometry processor
        
        Args:
            road_widths: Dictionary mapping road types to widths in meters
        """
        self.road_widths = road_widths or ROAD_WIDTHS
        
    def estimate_road_width(self, row: pd.Series) -> float:
        """
        Estimate road width based on OSM attributes
        
        Priority:
        1. Explicit 'width' tag
        2. Calculate from 'lanes' tag
        3. Use default based on 'highway' classification
        
        Args:
            row: Row from GeoDataFrame containing road attributes
            
        Returns:
            Estimated width in meters
        """
        # Check for explicit width tag
        if 'width' in row:
            width_val = row['width']
            # Handle the case where width might be an array or list
            if isinstance(width_val, (list, tuple)):
                width_val = width_val[0] if len(width_val) > 0 else None
            
            if width_val is not None and not (isinstance(width_val, float) and pd.isna(width_val)):
                try:
                    # Handle various width formats (e.g., "10 m", "10", "10.5")
                    width_str = str(width_val).replace('m', '').replace('M', '').strip()
                    return float(width_str)
                except (ValueError, AttributeError, TypeError):
                    pass
        
        # Calculate from lanes if available
        if 'lanes' in row:
            lanes_val = row['lanes']
            # Handle the case where lanes might be an array or list
            if isinstance(lanes_val, (list, tuple)):
                lanes_val = lanes_val[0] if len(lanes_val) > 0 else None
            
            if lanes_val is not None and not (isinstance(lanes_val, float) and pd.isna(lanes_val)):
                try:
                    lanes = int(lanes_val)
                    return lanes * LANE_WIDTH
                except (ValueError, TypeError):
                    pass
        
        # Use default based on highway type
        highway_type = row.get('highway', 'unknown')
        
        # Handle lists (sometimes OSM returns multiple types)
        if isinstance(highway_type, list):
            highway_type = highway_type[0] if highway_type else 'unknown'
        
        return self.road_widths.get(highway_type, DEFAULT_ROAD_WIDTH)
    
    def add_width_estimates(self, roads_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Add width estimates to roads GeoDataFrame
        
        Args:
            roads_gdf: GeoDataFrame containing road network
            
        Returns:
            GeoDataFrame with added 'estimated_width' column
        """
        logger.info("Estimating road widths...")
        
        roads_gdf = roads_gdf.copy()
        roads_gdf['estimated_width'] = roads_gdf.apply(self.estimate_road_width, axis=1)
        
        logger.info(f"Width estimation complete. Average width: {roads_gdf['estimated_width'].mean():.2f}m")
        
        return roads_gdf
    
    def create_road_polygons(self, roads_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Convert road centerlines to polygons by buffering
        
        Args:
            roads_gdf: GeoDataFrame with road centerlines and estimated widths
            
        Returns:
            GeoDataFrame with road polygons
        """
        logger.info("Creating road polygons from centerlines...")
        
        # Ensure we have width estimates
        if 'estimated_width' not in roads_gdf.columns:
            roads_gdf = self.add_width_estimates(roads_gdf)
        
        # Project to appropriate UTM zone for accurate buffering
        roads_projected = self._project_to_utm(roads_gdf)
        
        # Buffer each road by half its width (since buffer goes both sides)
        roads_projected['geometry'] = roads_projected.apply(
            lambda row: row.geometry.buffer(row['estimated_width'] / 2),
            axis=1
        )
        
        # Convert back to original CRS
        roads_polygons = roads_projected.to_crs(roads_gdf.crs)
        
        logger.info(f"Created {len(roads_polygons)} road polygons")
        
        return roads_polygons
    
    def _project_to_utm(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Project GeoDataFrame to appropriate UTM zone
        
        Args:
            gdf: GeoDataFrame in geographic coordinates
            
        Returns:
            GeoDataFrame projected to UTM
        """
        # Get the centroid of the data
        centroid = gdf.unary_union.centroid
        
        # Calculate UTM zone
        utm_zone = int((centroid.x + 180) / 6) + 1
        
        # Determine hemisphere
        hemisphere = 'north' if centroid.y >= 0 else 'south'
        
        # Create UTM CRS
        utm_crs = f"+proj=utm +zone={utm_zone} +{hemisphere} +ellps=WGS84 +datum=WGS84 +units=m +no_defs"
        
        logger.info(f"Projecting to UTM zone {utm_zone} {hemisphere}")
        
        return gdf.to_crs(utm_crs)
    
    def calculate_road_areas(self, roads_polygons: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Calculate area for each road polygon
        
        Args:
            roads_polygons: GeoDataFrame with road polygons
            
        Returns:
            GeoDataFrame with added 'area_m2' column
        """
        logger.info("Calculating road areas...")
        
        # Project to UTM for accurate area calculation
        roads_projected = self._project_to_utm(roads_polygons)
        
        # Calculate area in square meters
        roads_projected['area_m2'] = roads_projected.geometry.area
        
        # Convert back to original CRS
        roads_with_area = roads_projected.to_crs(roads_polygons.crs)
        
        total_area = roads_with_area['area_m2'].sum()
        logger.info(f"Total road area: {total_area:,.0f} m² ({total_area / 1_000_000:.2f} km²)")
        
        return roads_with_area
    
    def merge_overlapping_roads(self, roads_polygons: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Merge overlapping road polygons to avoid double-counting
        
        Args:
            roads_polygons: GeoDataFrame with road polygons
            
        Returns:
            GeoDataFrame with merged polygons
        """
        logger.info("Merging overlapping road polygons...")
        
        # Project to UTM
        roads_projected = self._project_to_utm(roads_polygons)
        
        # Dissolve all geometries into one
        merged = roads_projected.dissolve()
        
        # Convert back to original CRS
        merged = merged.to_crs(roads_polygons.crs)
        
        logger.info("Merge complete")
        
        return merged
    
    def get_width_statistics(self, roads_gdf: gpd.GeoDataFrame) -> Dict:
        """
        Get statistics about road widths
        
        Args:
            roads_gdf: GeoDataFrame with estimated widths
            
        Returns:
            Dictionary containing width statistics
        """
        if 'estimated_width' not in roads_gdf.columns:
            roads_gdf = self.add_width_estimates(roads_gdf)
        
        stats = {
            'mean_width': roads_gdf['estimated_width'].mean(),
            'median_width': roads_gdf['estimated_width'].median(),
            'min_width': roads_gdf['estimated_width'].min(),
            'max_width': roads_gdf['estimated_width'].max(),
            'std_width': roads_gdf['estimated_width'].std(),
        }
        
        return stats

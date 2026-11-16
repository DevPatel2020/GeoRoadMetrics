"""
OSM Data Downloader Module
Handles downloading road network data from OpenStreetMap
"""

import osmnx as ox
import geopandas as gpd
from typing import Optional, Tuple, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OSMDownloader:
    """Download road network data from OpenStreetMap"""
    
    def __init__(self):
        """Initialize OSM downloader with default settings"""
        # Configure OSMnx
        ox.settings.use_cache = True
        ox.settings.log_console = True
        
    def download_by_place(self, place_name: str, network_type: str = 'all') -> gpd.GeoDataFrame:
        """
        Download road network for a named place
        
        Args:
            place_name: Name of the place (e.g., "Manhattan, New York, USA")
            network_type: Type of network ('all', 'drive', 'walk', 'bike')
            
        Returns:
            GeoDataFrame containing road network edges
        """
        logger.info(f"Downloading road network for: {place_name}")
        
        try:
            # Download the street network
            G = ox.graph_from_place(place_name, network_type=network_type)
            
            # Convert to GeoDataFrame
            edges = ox.graph_to_gdfs(G, nodes=False, edges=True)
            
            logger.info(f"Downloaded {len(edges)} road segments")
            return edges
            
        except Exception as e:
            logger.error(f"Error downloading data for {place_name}: {e}")
            raise
    
    def download_by_bbox(self, 
                         north: float, 
                         south: float, 
                         east: float, 
                         west: float,
                         network_type: str = 'all') -> gpd.GeoDataFrame:
        """
        Download road network for a bounding box
        
        Args:
            north: Northern latitude
            south: Southern latitude
            east: Eastern longitude
            west: Western longitude
            network_type: Type of network ('all', 'drive', 'walk', 'bike')
            
        Returns:
            GeoDataFrame containing road network edges
        """
        logger.info(f"Downloading road network for bbox: ({north}, {south}, {east}, {west})")
        
        try:
            # Download the street network
            G = ox.graph_from_bbox(north, south, east, west, network_type=network_type)
            
            # Convert to GeoDataFrame
            edges = ox.graph_to_gdfs(G, nodes=False, edges=True)
            
            logger.info(f"Downloaded {len(edges)} road segments")
            return edges
            
        except Exception as e:
            logger.error(f"Error downloading data for bbox: {e}")
            raise
    
    def download_by_point(self,
                          latitude: float,
                          longitude: float,
                          distance: float = 5000,
                          network_type: str = 'all') -> gpd.GeoDataFrame:
        """
        Download road network within distance of a point
        
        Args:
            latitude: Latitude of center point
            longitude: Longitude of center point
            distance: Distance in meters from center point
            network_type: Type of network ('all', 'drive', 'walk', 'bike')
            
        Returns:
            GeoDataFrame containing road network edges
        """
        logger.info(f"Downloading road network around ({latitude}, {longitude}) within {distance}m")
        
        try:
            # Download the street network
            G = ox.graph_from_point((latitude, longitude), dist=distance, network_type=network_type)
            
            # Convert to GeoDataFrame
            edges = ox.graph_to_gdfs(G, nodes=False, edges=True)
            
            logger.info(f"Downloaded {len(edges)} road segments")
            return edges
            
        except Exception as e:
            logger.error(f"Error downloading data for point: {e}")
            raise
    
    def get_place_boundary(self, place_name: str) -> gpd.GeoDataFrame:
        """
        Get the boundary polygon for a named place
        
        Args:
            place_name: Name of the place
            
        Returns:
            GeoDataFrame containing the boundary polygon
        """
        logger.info(f"Downloading boundary for: {place_name}")
        
        try:
            # Get the place boundary
            boundary = ox.geocode_to_gdf(place_name)
            
            logger.info(f"Downloaded boundary for {place_name}")
            return boundary
            
        except Exception as e:
            logger.error(f"Error downloading boundary for {place_name}: {e}")
            raise
    
    def save_to_file(self, gdf: gpd.GeoDataFrame, filepath: str, driver: str = 'GeoJSON'):
        """
        Save GeoDataFrame to file
        
        Args:
            gdf: GeoDataFrame to save
            filepath: Output file path
            driver: Output format ('GeoJSON', 'GPKG', 'ESRI Shapefile')
        """
        logger.info(f"Saving data to {filepath}")
        
        try:
            gdf.to_file(filepath, driver=driver)
            logger.info(f"Data saved successfully")
            
        except Exception as e:
            logger.error(f"Error saving data: {e}")
            raise
    
    def load_from_file(self, filepath: str) -> gpd.GeoDataFrame:
        """
        Load GeoDataFrame from file
        
        Args:
            filepath: Input file path
            
        Returns:
            GeoDataFrame loaded from file
        """
        logger.info(f"Loading data from {filepath}")
        
        try:
            gdf = gpd.read_file(filepath)
            logger.info(f"Loaded {len(gdf)} features")
            return gdf
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

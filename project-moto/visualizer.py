"""
Visualization Module
Generates maps and charts for road surface analysis
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium import plugins
import pandas as pd
from typing import Optional, Dict, List
import logging
from pathlib import Path
from config import VIZ_CONFIG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = VIZ_CONFIG['dpi']


class Visualizer:
    """Generate visualizations for road surface analysis"""
    
    def __init__(self, output_dir: str = 'outputs'):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save output files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
    def plot_road_network(self, 
                          roads_gdf: gpd.GeoDataFrame,
                          boundary_gdf: Optional[gpd.GeoDataFrame] = None,
                          title: str = 'Road Network',
                          output_filename: str = 'road_network.png'):
        """
        Plot road network as static map
        
        Args:
            roads_gdf: GeoDataFrame containing roads
            boundary_gdf: Optional boundary polygon
            title: Plot title
            output_filename: Output filename
        """
        logger.info(f"Creating road network plot: {title}")
        
        fig, ax = plt.subplots(figsize=VIZ_CONFIG['figure_size'])
        
        # Plot boundary if provided
        if boundary_gdf is not None:
            boundary_gdf.plot(ax=ax, facecolor='none', edgecolor='red', 
                             linewidth=2, label='Boundary')
        
        # Plot roads
        roads_gdf.plot(ax=ax, color=VIZ_CONFIG['road_color'], 
                      alpha=VIZ_CONFIG['alpha'], linewidth=0.5)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        
        # Remove axis ticks for cleaner look
        ax.set_xticks([])
        ax.set_yticks([])
        
        plt.tight_layout()
        
        output_path = self.output_dir / output_filename
        plt.savefig(output_path, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved plot to {output_path}")
        
        plt.close()
        
    def plot_road_polygons(self,
                           roads_polygons: gpd.GeoDataFrame,
                           boundary_gdf: Optional[gpd.GeoDataFrame] = None,
                           color_by: Optional[str] = None,
                           title: str = 'Road Surface Coverage',
                           output_filename: str = 'road_polygons.png'):
        """
        Plot road polygons (buffered roads)
        
        Args:
            roads_polygons: GeoDataFrame containing road polygons
            boundary_gdf: Optional boundary polygon
            color_by: Column to use for coloring (e.g., 'highway', 'estimated_width')
            title: Plot title
            output_filename: Output filename
        """
        logger.info(f"Creating road polygons plot: {title}")
        
        fig, ax = plt.subplots(figsize=VIZ_CONFIG['figure_size'])
        
        # Plot boundary if provided
        if boundary_gdf is not None:
            boundary_gdf.plot(ax=ax, facecolor=VIZ_CONFIG['background_color'], 
                             edgecolor='black', linewidth=2)
        
        # Plot roads with optional coloring
        if color_by and color_by in roads_polygons.columns:
            roads_polygons.plot(ax=ax, column=color_by, 
                               cmap=VIZ_CONFIG['colormap'],
                               alpha=VIZ_CONFIG['alpha'],
                               legend=True,
                               legend_kwds={'title': color_by.replace('_', ' ').title()})
        else:
            roads_polygons.plot(ax=ax, color=VIZ_CONFIG['road_color'], 
                               alpha=VIZ_CONFIG['alpha'])
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        
        # Remove axis ticks
        ax.set_xticks([])
        ax.set_yticks([])
        
        plt.tight_layout()
        
        output_path = self.output_dir / output_filename
        plt.savefig(output_path, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved plot to {output_path}")
        
        plt.close()
        
    def plot_area_by_road_type(self,
                                roads_gdf: gpd.GeoDataFrame,
                                title: str = 'Road Area by Type',
                                output_filename: str = 'area_by_type.png'):
        """
        Create bar chart of road area by highway type
        
        Args:
            roads_gdf: GeoDataFrame with 'highway' and 'area_m2' columns
            title: Plot title
            output_filename: Output filename
        """
        logger.info(f"Creating area by road type chart")
        
        if 'area_m2' not in roads_gdf.columns or 'highway' not in roads_gdf.columns:
            logger.warning("Missing required columns for area by type chart")
            return
        
        # Group by highway type
        area_by_type = roads_gdf.groupby('highway')['area_m2'].sum().sort_values(ascending=False)
        
        # Convert to km²
        area_by_type_km2 = area_by_type / 1_000_000
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        area_by_type_km2.plot(kind='bar', ax=ax, color='steelblue')
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Road Type', fontsize=12)
        ax.set_ylabel('Area (km²)', fontsize=12)
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for i, v in enumerate(area_by_type_km2):
            ax.text(i, v + 0.01, f'{v:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        output_path = self.output_dir / output_filename
        plt.savefig(output_path, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved chart to {output_path}")
        
        plt.close()
        
    def plot_width_distribution(self,
                                 roads_gdf: gpd.GeoDataFrame,
                                 title: str = 'Road Width Distribution',
                                 output_filename: str = 'width_distribution.png'):
        """
        Create histogram of road widths
        
        Args:
            roads_gdf: GeoDataFrame with 'estimated_width' column
            title: Plot title
            output_filename: Output filename
        """
        logger.info(f"Creating width distribution chart")
        
        if 'estimated_width' not in roads_gdf.columns:
            logger.warning("Missing 'estimated_width' column")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        roads_gdf['estimated_width'].hist(bins=30, ax=ax, color='coral', edgecolor='black')
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Road Width (m)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        
        # Add mean line
        mean_width = roads_gdf['estimated_width'].mean()
        ax.axvline(mean_width, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {mean_width:.2f}m')
        ax.legend()
        
        plt.tight_layout()
        
        output_path = self.output_dir / output_filename
        plt.savefig(output_path, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved chart to {output_path}")
        
        plt.close()
        
    def create_interactive_map(self,
                               roads_gdf: gpd.GeoDataFrame,
                               boundary_gdf: Optional[gpd.GeoDataFrame] = None,
                               output_filename: str = 'interactive_map.html',
                               max_features: int = 5000):
        """
        Create interactive Folium map
        
        Args:
            roads_gdf: GeoDataFrame containing roads
            boundary_gdf: Optional boundary polygon
            output_filename: Output filename
            max_features: Maximum number of features to include (to prevent memory issues)
        """
        logger.info("Creating interactive map")
        
        try:
            # Sample data if too large to prevent memory issues
            if len(roads_gdf) > max_features:
                logger.warning(f"Dataset has {len(roads_gdf)} features. Sampling {max_features} for interactive map to prevent memory issues.")
                roads_sample = roads_gdf.sample(n=max_features, random_state=42)
            else:
                roads_sample = roads_gdf
            
            # Get center point
            centroid = roads_sample.unary_union.centroid
            center_lat, center_lon = centroid.y, centroid.x
            
            # Create map
            m = folium.Map(location=[center_lat, center_lon], 
                          zoom_start=12,
                          tiles='OpenStreetMap')
            
            # Add boundary if provided
            if boundary_gdf is not None:
                try:
                    folium.GeoJson(
                        boundary_gdf.to_json(),
                        name='Boundary',
                        style_function=lambda x: {
                            'fillColor': 'transparent',
                            'color': 'red',
                            'weight': 3
                        }
                    ).add_to(m)
                except Exception as e:
                    logger.warning(f"Could not add boundary to map: {e}")
            
            # Add roads (simplified for large datasets)
            try:
                # Simplify geometries for better performance
                roads_simplified = roads_sample.copy()
                roads_simplified['geometry'] = roads_simplified.geometry.simplify(tolerance=0.0001)
                
                folium.GeoJson(
                    roads_simplified.to_json(),
                    name='Roads',
                    style_function=lambda x: {
                        'color': '#000000',
                        'weight': 2,
                        'opacity': 0.9
                    }
                ).add_to(m)
            except Exception as e:
                logger.warning(f"Could not add roads to map: {e}")
            
            # Add layer control
            folium.LayerControl().add_to(m)
            
            # Add fullscreen button
            plugins.Fullscreen().add_to(m)
            
            output_path = self.output_dir / output_filename
            m.save(str(output_path))
            logger.info(f"Saved interactive map to {output_path}")
            
        except MemoryError:
            logger.error("MemoryError: Dataset too large for interactive map. Skipping interactive map generation.")
            logger.info("Static maps have been generated successfully. Check the PNG files instead.")
        except Exception as e:
            logger.error(f"Error creating interactive map: {e}")
            logger.info("Continuing with analysis. Static maps are still available.")
        
    def create_summary_dashboard(self,
                                  roads_gdf: gpd.GeoDataFrame,
                                  stats: Dict,
                                  output_filename: str = 'summary_dashboard.png'):
        """
        Create a summary dashboard with multiple visualizations
        
        Args:
            roads_gdf: GeoDataFrame with road data
            stats: Dictionary containing analysis statistics
            output_filename: Output filename
        """
        logger.info("Creating summary dashboard")
        
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Road network map
        ax1 = fig.add_subplot(gs[0:2, 0:2])
        roads_gdf.plot(ax=ax1, color=VIZ_CONFIG['road_color'], alpha=0.7, linewidth=0.5)
        ax1.set_title('Road Network', fontsize=14, fontweight='bold')
        ax1.set_xticks([])
        ax1.set_yticks([])
        
        # 2. Statistics text
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.axis('off')
        stats_text = f"""
        ROAD SURFACE ANALYSIS
        
        Total Road Area:
        {stats.get('total_area_m2', 0):,.0f} m²
        {stats.get('total_area_km2', 0):.2f} km²
        
        Coverage:
        {stats.get('coverage_percentage', 0):.2f}% of total area
        
        Road Count:
        {stats.get('road_count', 0):,} segments
        
        Average Width:
        {stats.get('avg_width', 0):.2f} m
        """
        ax2.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                verticalalignment='center')
        
        # 3. Area by type (if available)
        if 'highway' in roads_gdf.columns and 'area_m2' in roads_gdf.columns:
            ax3 = fig.add_subplot(gs[1, 2])
            area_by_type = roads_gdf.groupby('highway')['area_m2'].sum().sort_values(ascending=False).head(10)
            area_by_type.plot(kind='barh', ax=ax3, color='steelblue')
            ax3.set_title('Top 10 Road Types by Area', fontsize=12, fontweight='bold')
            ax3.set_xlabel('Area (m²)')
        
        # 4. Width distribution
        if 'estimated_width' in roads_gdf.columns:
            ax4 = fig.add_subplot(gs[2, :])
            roads_gdf['estimated_width'].hist(bins=30, ax=ax4, color='coral', edgecolor='black')
            ax4.set_title('Road Width Distribution', fontsize=12, fontweight='bold')
            ax4.set_xlabel('Width (m)')
            ax4.set_ylabel('Frequency')
        
        plt.suptitle('Road Surface Area Analysis Dashboard', fontsize=18, fontweight='bold', y=0.98)
        
        output_path = self.output_dir / output_filename
        plt.savefig(output_path, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved dashboard to {output_path}")
        
        plt.close()

"""
Configuration file for Project Moto
Contains default road widths and other constants
"""

# Road width defaults in meters based on OSM highway classification
ROAD_WIDTHS = {
    'motorway': 25.0,
    'motorway_link': 12.0,
    'trunk': 20.0,
    'trunk_link': 10.0,
    'primary': 15.0,
    'primary_link': 8.0,
    'secondary': 12.0,
    'secondary_link': 7.0,
    'tertiary': 10.0,
    'tertiary_link': 6.0,
    'unclassified': 8.0,
    'residential': 7.0,
    'living_street': 6.0,
    'service': 5.0,
    'pedestrian': 4.0,
    'track': 3.0,
    'footway': 2.0,
    'bridleway': 2.0,
    'steps': 1.5,
    'path': 2.0,
    'cycleway': 2.5,
}

# Default width for unknown road types
DEFAULT_ROAD_WIDTH = 6.0

# Lane width in meters (used when 'lanes' tag is available)
LANE_WIDTH = 3.5

# Network types for OSMnx
NETWORK_TYPE = 'all'  # Options: 'all', 'drive', 'walk', 'bike'

# Coordinate reference systems
WGS84_CRS = 'EPSG:4326'  # Geographic coordinate system
UTM_CRS = None  # Will be determined based on location

# Visualization settings
VIZ_CONFIG = {
    'figure_size': (15, 15),
    'dpi': 300,
    'road_color': '#000000',  # Black for better visibility
    'background_color': '#ECEFF4',
    'colormap': 'viridis',
    'alpha': 0.8,  # Slightly increased for better visibility
}

# Report settings
REPORT_CONFIG = {
    'title': 'Road Surface Area Analysis Report',
    'author': 'Project Moto',
    'include_maps': True,
    'include_charts': True,
    'include_statistics': True,
}

# OSM tags to download
OSM_TAGS = {
    'highway': True,
}

# Road types to exclude from analysis (optional)
EXCLUDE_ROAD_TYPES = [
    # 'footway',
    # 'steps',
    # 'path',
]

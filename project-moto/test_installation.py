"""
Test script to verify Project Moto installation
"""

import sys

def test_imports():
    """Test that all required packages can be imported"""
    print("Testing package imports...")
    
    required_packages = [
        ('osmnx', 'OSMnx'),
        ('geopandas', 'GeoPandas'),
        ('shapely', 'Shapely'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
        ('folium', 'Folium'),
    ]
    
    failed = []
    
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError as e:
            print(f"  ✗ {name} - {e}")
            failed.append(name)
    
    if failed:
        print(f"\n❌ Failed to import: {', '.join(failed)}")
        print("Please install missing packages with: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All packages imported successfully!")
        return True


def test_modules():
    """Test that all project modules can be imported"""
    print("\nTesting project modules...")
    
    modules = [
        'config',
        'osm_downloader',
        'road_geometry',
        'visualizer',
        'road_analyzer',
    ]
    
    failed = []
    
    for module in modules:
        try:
            __import__(module)
            print(f"  ✓ {module}")
        except ImportError as e:
            print(f"  ✗ {module} - {e}")
            failed.append(module)
    
    if failed:
        print(f"\n❌ Failed to import modules: {', '.join(failed)}")
        return False
    else:
        print("\n✅ All project modules imported successfully!")
        return True


def test_osmnx():
    """Test OSMnx functionality"""
    print("\nTesting OSMnx functionality...")
    
    try:
        import osmnx as ox
        print(f"  OSMnx version: {ox.__version__}")
        
        # Test basic geocoding
        print("  Testing geocoding...")
        location = ox.geocode("Times Square, New York, USA")
        print(f"  ✓ Geocoded Times Square: {location}")
        
        print("\n✅ OSMnx is working correctly!")
        return True
        
    except Exception as e:
        print(f"\n❌ OSMnx test failed: {e}")
        return False


def test_geopandas():
    """Test GeoPandas functionality"""
    print("\nTesting GeoPandas functionality...")
    
    try:
        import geopandas as gpd
        from shapely.geometry import Point
        
        print(f"  GeoPandas version: {gpd.__version__}")
        
        # Create a simple GeoDataFrame
        gdf = gpd.GeoDataFrame(
            {'name': ['Test']},
            geometry=[Point(0, 0)],
            crs='EPSG:4326'
        )
        
        print(f"  ✓ Created test GeoDataFrame")
        print(f"  ✓ CRS: {gdf.crs}")
        
        print("\n✅ GeoPandas is working correctly!")
        return True
        
    except Exception as e:
        print(f"\n❌ GeoPandas test failed: {e}")
        return False


def main():
    """Run all tests"""
    print("=" * 60)
    print("Project Moto - Installation Test")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_modules,
        test_geopandas,
        test_osmnx,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"\n❌ Test failed with error: {e}")
            results.append(False)
        print()
    
    print("=" * 60)
    if all(results):
        print("✅ ALL TESTS PASSED!")
        print("Project Moto is ready to use.")
        print("\nTry running: python main.py --place 'Manhattan, New York, USA'")
    else:
        print("❌ SOME TESTS FAILED")
        print("Please fix the issues above before using Project Moto.")
        return 1
    print("=" * 60)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""
Setup and Installation Script for Project Moto
Automates the installation process
"""

import subprocess
import sys
import os
from pathlib import Path


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*60)
    print(text)
    print("="*60 + "\n")


def check_python_version():
    """Check if Python version is compatible"""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        return False
    
    print("✅ Python version is compatible")
    return True


def install_dependencies():
    """Install required Python packages"""
    print_header("Installing Dependencies")
    
    print("Installing packages from requirements.txt...")
    
    try:
        subprocess.check_call([
            sys.executable, 
            "-m", 
            "pip", 
            "install", 
            "-r", 
            "requirements.txt"
        ])
        print("\n✅ All dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error installing dependencies: {e}")
        return False


def create_directories():
    """Create necessary directories"""
    print_header("Creating Directories")
    
    directories = [
        'outputs',
        'examples',
    ]
    
    for directory in directories:
        path = Path(directory)
        path.mkdir(exist_ok=True, parents=True)
        print(f"✓ Created {directory}/")
    
    print("\n✅ All directories created")
    return True


def run_tests():
    """Run installation tests"""
    print_header("Running Installation Tests")
    
    try:
        result = subprocess.run(
            [sys.executable, "test_installation.py"],
            capture_output=True,
            text=True
        )
        
        print(result.stdout)
        
        if result.returncode == 0:
            print("✅ All tests passed")
            return True
        else:
            print("❌ Some tests failed")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"❌ Error running tests: {e}")
        return False


def print_next_steps():
    """Print next steps for the user"""
    print_header("Setup Complete!")
    
    print("🎉 Project Moto is ready to use!\n")
    print("Next steps:\n")
    print("1. Try a quick test:")
    print("   python main.py --place \"Manhattan, New York, USA\"\n")
    print("2. Run an example:")
    print("   python examples/basic_usage.py\n")
    print("3. Read the documentation:")
    print("   - README.md - Full documentation")
    print("   - QUICKSTART.md - Quick start guide\n")
    print("4. Explore the examples:")
    print("   - examples/basic_usage.py - Basic usage patterns")
    print("   - examples/compare_cities.py - Compare multiple cities\n")
    print("Happy analyzing! 🚗🛣️")


def main():
    """Main setup function"""
    print_header("Project Moto - Setup Script")
    print("This script will install all dependencies and set up Project Moto\n")
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    if not create_directories():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("\n⚠️  Installation failed. Please install dependencies manually:")
        print("   pip install -r requirements.txt")
        sys.exit(1)
    
    # Run tests
    if not run_tests():
        print("\n⚠️  Some tests failed, but you can still try using the tool.")
        print("   If you encounter issues, check that all dependencies are installed correctly.")
    
    # Print next steps
    print_next_steps()


if __name__ == '__main__':
    main()

#!/bin/bash

echo "╔════════════════════════════════════════════════════════╗"
echo "║   MLOps Pipeline - Project Verification               ║"
echo "╚════════════════════════════════════════════════════════╝"
echo ""

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

errors=0

# Check Python version
echo -e "${BLUE}Checking Python version...${NC}"
python_version=$(python --version 2>&1 | awk '{print $2}')
if python -c 'import sys; exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo -e "${GREEN}✓${NC} Python version: $python_version"
else
    echo -e "${RED}✗${NC} Python version: $python_version (need 3.10+)"
    ((errors++))
fi
echo ""

# Check required files
echo -e "${BLUE}Checking required files...${NC}"
required_files=(
    "src/preprocess.py"
    "src/train.py"
    "src/monitor.py"
    "api/main.py"
    "api/schemas.py"
    "Dockerfile"
    "docker-compose.yml"
    ".github/workflows/ml_pipeline.yml"
    "requirements.txt"
    "setup.py"
    "README.md"
    "ARCHITECTURE.md"
)

for file in "${required_files[@]}"; do
    if [ -f "$file" ]; then
        echo -e "${GREEN}✓${NC} $file"
    else
        echo -e "${RED}✗${NC} $file (MISSING)"
        ((errors++))
    fi
done
echo ""

# Check required directories
echo -e "${BLUE}Checking required directories...${NC}"
required_dirs=(
    "src"
    "api"
    "data"
    ".github/workflows"
)

for dir in "${required_dirs[@]}"; do
    if [ -d "$dir" ]; then
        echo -e "${GREEN}✓${NC} $dir"
    else
        echo -e "${RED}✗${NC} $dir (MISSING)"
        ((errors++))
    fi
done
echo ""

# Count lines of code
echo -e "${BLUE}Code Statistics...${NC}"
total_lines=$(find src api -name "*.py" -type f -exec wc -l {} + 2>/dev/null | tail -1 | awk '{print $1}')
python_files=$(find src api -name "*.py" -type f | wc -l)
echo -e "${GREEN}✓${NC} Total Python files: $python_files"
echo -e "${GREEN}✓${NC} Total lines of code: $total_lines"
echo ""

# Check imports
echo -e "${BLUE}Checking key imports...${NC}"
python << 'PYTHON'
imports_to_check = {
    'pandas': 'Data manipulation',
    'numpy': 'Numerical computing',
    'sklearn': 'Machine learning',
    'mlflow': 'Experiment tracking',
    'fastapi': 'Web framework',
    'pydantic': 'Data validation',
    'evidently': 'Drift detection',
}

import sys
import importlib

all_ok = True
for module, description in imports_to_check.items():
    try:
        importlib.import_module(module)
        print(f"✓ {module}: {description}")
    except ImportError:
        print(f"✗ {module}: NOT INSTALLED (needs: pip install -r requirements.txt)")
        all_ok = False

if not all_ok:
    sys.exit(1)
PYTHON

if [ $? -eq 0 ]; then
    echo ""
else
    ((errors++))
fi

# Check project structure
echo -e "${BLUE}Project Structure Verification...${NC}"
echo ""
echo "Directory Layout:"
tree -L 2 -I '__pycache__|*.pyc|.pytest_cache' 2>/dev/null || find . -maxdepth 2 -not -path '*/\.*' -type d | sed 's|^\./||' | sort

echo ""
echo "════════════════════════════════════════════════════════"
echo ""

if [ $errors -eq 0 ]; then
    echo -e "${GREEN}✓ Project verification completed successfully!${NC}"
    echo ""
    echo "Next steps:"
    echo "  1. Install dependencies: pip install -r requirements.txt"
    echo "  2. Run setup:           python setup.py"
    echo "  3. Start API:           uvicorn api.main:app --reload"
    echo "  4. View API docs:       http://localhost:8000/docs"
    exit 0
else
    echo -e "${RED}✗ Project verification failed with $errors error(s)${NC}"
    echo ""
    echo "Please fix the issues above and run verification again."
    exit 1
fi

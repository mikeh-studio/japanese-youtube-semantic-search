#!/bin/bash
#
# Full Evaluation Pipeline
# Runs evaluation and generates all visualizations
#

echo "=========================================="
echo "YouTube Search Evaluation Pipeline"
echo "=========================================="
echo ""

# Check if matplotlib is installed
python3 -c "import matplotlib" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Installing visualization dependencies..."
    pip install matplotlib scipy
    if [ $? -ne 0 ]; then
        echo "Error: Failed to install dependencies"
        exit 1
    fi
fi

# Run evaluation
echo "Step 1: Running evaluation..."
echo "----------------------------"
python3 evaluation.py

if [ $? -ne 0 ]; then
    echo "Error: Evaluation failed"
    exit 1
fi

echo ""
echo "Step 2: Generating visualizations..."
echo "-------------------------------------"
python3 visualize_metrics.py

if [ $? -ne 0 ]; then
    echo "Error: Visualization failed"
    exit 1
fi

echo ""
echo "=========================================="
echo "Evaluation Complete!"
echo "=========================================="
echo ""
echo "Generated files:"
echo "  - evaluation_report.json (raw data)"
echo "  - evaluation_report.txt (text summary)"
echo "  - precision_recall.png"
echo "  - latency_distribution.png"
echo "  - mrr_by_query.png"
echo "  - metrics_summary.png"
echo ""
echo "Next steps:"
echo "  1. Review the visualizations"
echo "  2. Check evaluation_report.txt for details"
echo "  3. Use insights to improve search quality"
echo ""

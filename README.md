# AquaScan AI — SIH26057
Windows: extract ZIP, install Python 3.11, double-click run.bat. Alternatively run `python -m pip install -r requirements.txt` then `python -m streamlit run app.py` in VS Code. No API key required.
## Demo
Select simulated survey, inspect original/enhanced imagery, feature table, DBSCAN scatter and validation. Change epsilon to demonstrate density sensitivity. Upload a real sonar image and a same-size binary hotspot mask to validate against manual annotations.
## Method
Median filtering, CLAHE, thresholding, morphology, contour features, normalized spatial coordinates and standardized acoustic/shape features, DBSCAN, convex hull hotspot masks, pixel-level evaluation. Epsilon controls neighborhood radius; min_samples controls minimum neighborhood population. Noise label is -1. Synthetic reference ellipses are generated independently of detection. Real debris identification is not established by clustering alone.
## Limitations
Synthetic data is not real survey evidence. No real dataset included. No geographic calibration. CSV feature and PNG overlay exports plus text summary; PDF report, K-means baseline, annotation CSV and manual drawing interface are not included in this quick build.

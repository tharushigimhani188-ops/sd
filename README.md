# Carrying Capacity Decision Support System (DSS)

## Single-folder layout (NO data folder)
Put everything in ONE folder:

- app.py
- requirements.txt
- All.geojson (preferred) OR All.shp + .dbf/.shx/.prj/.cpg
- all_with_QLI.xlsx (optional)
- Forest Cover.geojson (optional)
- Water Bodies.geojson (optional)
- Wildlife Conservation Area.geojson (optional)
- Area Above 5000 feet.geojson (optional)
- Low Risk Areas to Disasters.geojson (optional)
- sd_model.png (optional SD diagram image)

## Run (Anaconda Prompt)
```bash
conda create -n cc_dss python=3.11 -y
conda activate cc_dss
pip install -r requirements.txt
streamlit run app.py
```

## Fixes included
- Search → select → map zoom + BLUE highlight works.
- No IndexError from `.iloc[0]` on empty selection.
- Metrics/text visible (CSS fixed).
- Light basemap label is “Light basemap”.
- Environmental overlays with tick boxes on/off.

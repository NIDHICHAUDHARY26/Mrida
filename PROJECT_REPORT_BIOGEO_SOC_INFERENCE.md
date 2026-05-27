# BioGeo SOC Inference Project Report

## 1. Project Overview

`BioGeo_SOC_Inference` is a Gujarat-focused soil intelligence project that predicts **Soil Organic Carbon (SOC)** for a user-selected location and then converts that prediction into practical agronomy outputs such as crop suitability, fertilizer guidance, irrigation advice, sowing windows, yield estimation, downloadable reports, village nutrient summaries, and AI-assisted question answering.

At a high level, the project combines:

- Remote sensing style features from **Sentinel Hub Sentinel-2**
- Climate features from **NASA POWER**
- Soil texture from **ISRIC SoilGrids**
- Government soil chemistry and validation data from **Gujarat Soil Health Card CSV**
- Machine learning models: **Random Forest + XGBoost ensemble**
- User interfaces: **Streamlit app** and **MCP server**
- Knowledge retrieval: **ChromaDB + sentence-transformers**
- Optional photo diagnosis through **OpenRouter vision models**

The repo is not just a single prediction script. It is a full application stack with:

- Data collection and dataset-building scripts
- Model training and inference pipeline
- Validation and recommendation engines
- A web dashboard
- Report generation in PDF/HTML
- AI tool server integration

## 2. What This Project Does

The main business goal of the project is:

1. Accept a village or place in Gujarat.
2. Convert that place into latitude/longitude using local lookup and/or geocoding.
3. Collect or derive environmental features for that location.
4. Run an ensemble SOC prediction model.
5. Compare the prediction against government Soil Health Card ground truth when possible.
6. Explain soil quality and generate agriculture recommendations.
7. Present everything in a dashboard and exportable report.

In practical terms, the project answers:

- What is the predicted SOC at this location?
- How uncertain is that prediction?
- What are the relevant satellite, climate, texture, and chemical indicators?
- Does the location look healthy or degraded?
- Which crops are suitable?
- What fertilizer and irrigation actions should be taken?
- How does this compare with nearby blocks?
- What do ICAR-style agronomy guidelines say?

## 3. Main Workflow

## 3.1 User Flow in the App

The Streamlit app in `app.py` drives the main user experience.

Typical user flow:

1. User enters a village or place name.
2. The app geocodes the location.
3. The app calls `src.inference.predict_soc(...)`.
4. The inference layer fetches or derives all required features.
5. The ensemble model predicts SOC.
6. The app fetches validation SOC from the Gujarat Soil Health Card CSV.
7. The app computes agronomy outputs from `src.reco`.
8. The app renders charts, maps, metrics, soil score, crop recommendations, and report downloads.
9. Optional sections provide:
   - Soil AI Q&A
   - Crop photo diagnosis
   - Weather display
   - Nutrient deficiency summaries

## 3.2 Technical Pipeline

End-to-end pipeline:

1. **Location input**
   - Parsed by `parse_location_input`.
   - Geocoded by `geocode_location`.

2. **Geocoding strategy**
   - First tries local Gujarat lookup from configured known locations.
   - Then falls back to Nominatim geocoding.

3. **Feature collection**
   - Sentinel Hub for spectral indices
   - NASA POWER for rainfall and temperature
   - SoilGrids for clay/sand texture
   - Gujarat SHC CSV or block config for Fe/Zn/salinity

4. **Fallback handling**
   - If Sentinel fails, NASA-derived proxy spectral values are used.
   - If SoilGrids fails, default clay/sand texture is used.
   - If chemical lookup fails, Gujarat average values are used.
   - If weather key is absent, weather section is skipped.

5. **Model inference**
   - RF model prediction
   - XGB model prediction
   - Weighted ensemble result
   - Uncertainty estimated from disagreement between models

6. **Validation**
   - SOC compared with village/block/district/state SHC-derived SOC using `validator.py`

7. **Agronomy layer**
   - Soil score
   - Crop recommendations
   - Fertilizer recommendations
   - Carbon sequestration estimate
   - Irrigation plan
   - Sowing calendar
   - Yield estimate

8. **Presentation layer**
   - Metrics cards
   - Plotly charts
   - Folium maps
   - PDF and HTML reports
   - MCP tools
   - Soil AI and photo diagnosis

## 4. Methodology

## 4.1 SOC Target Methodology

This project does not rely on direct lab SOC measurements in a separate tiny dataset. Instead, it derives SOC from the Gujarat Soil Health Card dataset using count-based category midpoints.

Used in `src.config.py` and `src.validator.py`:

- `OC_High` is mapped to `10.0 g/kg`
- `OC_Medium` is mapped to `6.0 g/kg`
- `OC_Low` is mapped to `3.0 g/kg`

Formula:

`SOC = (High*10 + Medium*6 + Low*3) / Total`

This creates consistent target SOC values for:

- Village level
- Block level
- District level
- State level fallback

## 4.2 Feature Engineering Methodology

The training and inference features are a mix of:

- Spectral indices
- Soil texture
- Climate
- Chemical sufficiency/salinity
- Geographic encoding

Final feature set used by training/inference:

- `ndvi`
- `evi`
- `ndwi`
- `bsi`
- `swir1`
- `clay_pct`
- `sand_pct`
- `rainfall`
- `temperature`
- `fe_ratio`
- `zn_ratio`
- `salinity`
- `lat`
- `lon`

Why this is important:

- Spectral features capture vegetation and surface signals.
- Texture features help explain soil structure and retention.
- Climate features explain long-term organic matter dynamics.
- Chemical features improve local agronomic realism.
- Latitude/longitude reduce geographic ambiguity and help the model separate inland/coastal or north/south patterns.

## 4.3 Model Training Methodology

Training is implemented in `src/train.py`.

Important training decisions:

- Uses **RandomForestRegressor**
- Uses **XGBRegressor**
- Applies **log transform** to SOC during training
- Uses **block-level train/validation/test split** to reduce spatial leakage
- Computes validation-based ensemble weights
- Enforces a **minimum RF weight floor of 70%**

Why block-level split matters:

- Villages from the same block are geographically similar.
- Random row split would leak local spatial patterns.
- Block-based splitting makes evaluation more realistic.

## 4.4 Inference Methodology

Inference is implemented in `src/inference.py`.

Important design choices:

- Each external API has a hard timeout.
- Multiple steps use `ThreadPoolExecutor`.
- Kutch/coastal slow zones may skip Sentinel and go directly to NASA fallback.
- The pipeline is designed to keep giving a result even when one or more external services fail.

This means the system is optimized for **robust production inference**, not just best-case research accuracy.

## 5. Models Used

## 5.1 Main Prediction Models

Stored in `models/` at runtime:

- `models/rf_model.pkl`
- `models/xgb_model.pkl`
- `models/ensemble_weights.pkl`

Model roles:

- **Random Forest**
  - Stable baseline model
  - Strong enough that the code enforces a minimum 70% ensemble contribution

- **XGBoost**
  - Gradient boosting model
  - Adds complementary signal beyond RF

- **Weighted Ensemble**
  - Final prediction = weighted RF + weighted XGB
  - Weights learned from validation performance

## 5.2 Auxiliary Models

- `all-MiniLM-L6-v2`
  - Used inside `src/kb.py`
  - Generates embeddings for ChromaDB semantic search

- OpenRouter vision models in `src/Photo.py`
  - `google/gemini-2.0-flash-exp:free`
  - `qwen/qwen-2.5-vl-7b-instruct:free`

These are not part of the SOC regression model, but they are part of the broader product.

## 6. APIs and External Services

## 6.1 Sentinel Hub

Used in `src/inference.py`.

Endpoints:

- OAuth token:
  - `https://services.sentinel-hub.com/auth/realms/main/protocol/openid-connect/token`
- Processing API:
  - `https://services.sentinel-hub.com/api/v1/process`

Purpose:

- Pulls Sentinel-2 L2A imagery
- Computes:
  - NDVI
  - EVI
  - NDWI
  - BSI
  - SWIR1

Auth:

- `SENTINEL_CLIENT_ID`
- `SENTINEL_CLIENT_SECRET`

## 6.2 NASA POWER API

Used in `src/inference.py` and `src/Generate_training_data.py`.

Endpoint:

- `https://power.larc.nasa.gov/api/temporal/daily/point`

Purpose:

- Rainfall
- Temperature
- Moisture and radiation proxies
- Also used to generate fallback spectral-like estimates when Sentinel is unavailable

## 6.3 ISRIC SoilGrids API

Used in `src/inference.py`.

Endpoint:

- `https://rest.isric.org/soilgrids/v2.0/properties/query`

Purpose:

- Soil texture lookup
- Specifically clay and sand percentages

## 6.4 Nominatim / OpenStreetMap Geocoding

Used in:

- `app.py`
- `services/geocode_service.py`
- `src/inference.py`
- `src/validator.py`

Endpoint:

- `https://nominatim.openstreetmap.org/reverse`

Purpose:

- Reverse geocoding
- District/block/village hints
- Resolving user-entered location names

## 6.5 OpenWeatherMap-Like Weather Integration

The app contains weather-loading logic in `app.py`, including `_load_env_weather()` and `fetch_weather(...)`.

Purpose:

- Temperature
- Humidity
- Wind
- Pressure
- Visibility

This is used in the dashboard and recommendations.

The exact provider key is environment-based and used only if present.

## 6.6 OpenRouter

Used in `src/Photo.py` and mirrored inside the photo-diagnosis section of `app.py`.

Endpoint:

- `https://openrouter.ai/api/v1/chat/completions`

Purpose:

- Diagnose crop photos for deficiency/disease/pest signs

Auth:

- `OPENROUTER_API_KEY`

## 6.7 Soil Health Dashboard / Government GraphQL Source

Used in `src/download.py`.

Endpoint:

- `https://soilhealth4.dac.gov.in/`

Purpose:

- Download/parse Gujarat soil health village/block/district data from the portal
- This appears to be part of the dataset acquisition workflow

## 7. Servers and Interfaces

## 7.1 Streamlit Web App

Primary UI entrypoint:

- `app.py`

Purpose:

- Main end-user dashboard
- Search location
- Run prediction
- Show metrics, charts, maps, reports, recommendations, AI sections

## 7.2 MCP Server

There are two MCP-related implementations:

- `mcp_app/server.py` + `mcp_app/tools.py`
- `mcp.py`

### Modern MCP path

- `mcp_app/server.py` creates `FastMCP("Mrida")`
- `mcp_app/tools.py` registers the tool functions
- `services/soil_service.py` contains the shared business logic

This is the cleaner, service-based structure.

### Legacy / duplicated MCP path

- `mcp.py` still contains older inline MCP tool implementations
- It also begins by importing `main` from `mcp_app.server`

This file looks partially transitional and should be treated carefully.

## 7.3 Chroma Persistent Store

Knowledge base storage path:

- `data/kb/`

Contains:

- Chroma sqlite DB
- Vector index binary files

Purpose:

- Store semantic agronomy knowledge for question answering

## 8. Datasets

## 8.1 `data/Gujarat_Soil_Health_All_Levels.csv`

This is the core government-style reference dataset in the repo.

Observed details from the file:

- Rows: `14504`
- Contains mixed levels:
  - `STATE`
  - `DISTRICT`
  - `BLOCK`
  - `VILLAGE`

Main columns include:

- Administrative:
  - `Level`, `State`, `District`, `District_Code`, `Block`, `Block_Code`, `Village`, `Village_Code`, `Cycle`

- SOC / organic carbon:
  - `OC_High`, `OC_Medium`, `OC_Low`, `OC_Total`

- Macronutrients:
  - `N_*`, `P_*`, `K_*`

- Micronutrients:
  - `Fe_*`, `Zn_*`, `Cu_*`, `B_*`, `Mn_*`, `S_*`

- Soil condition:
  - `pH_*`
  - `EC_*`

Project usage:

- Builds block-level `BLOCK_DATA`
- Computes validation SOC
- Computes village/block/district/state averages
- Supplies Fe/Zn/salinity ratios
- Supplies nutrient deficiency percentages
- Powers village search

This dataset is the most important structured domain dataset in the repo.

## 8.1A Other Data Used Beyond Soil Health Card

The project does **not** rely only on Soil Health Card data. The SHC CSV is the main government reference dataset, but the prediction system also uses several additional data sources during training and inference.

### A. Sentinel-2 Satellite Data

Source:

- Sentinel Hub APIs

Used in:

- `src/inference.py`

Purpose:

- Provides remote-sensing spectral features used for SOC prediction:
  - `ndvi`
  - `evi`
  - `ndwi`
  - `bsi`
  - `swir1`

Why it matters:

- These are some of the most important live predictive features in the model.
- They help estimate vegetation vigor, soil exposure, moisture, and surface conditions around the queried location.

### B. NASA POWER Climate Data

Source:

- NASA POWER API

Used in:

- `src/inference.py`
- `src/Generate_training_data.py`

Purpose:

- Provides:
  - rainfall
  - temperature
  - moisture/radiation related values used internally for fallback logic

Why it matters:

- Climate strongly affects SOC behavior through decomposition, biomass production, and moisture conditions.
- The project also uses NASA data as a fallback path when Sentinel-derived features are unavailable.

### C. ISRIC SoilGrids Data

Source:

- SoilGrids API

Used in:

- `src/inference.py`

Purpose:

- Provides soil texture values such as:
  - `clay_pct`
  - `sand_pct`

Why it matters:

- Texture influences water retention, nutrient holding capacity, and SOC stability.
- These features are part of the trained model input vector.

### D. Geolocation and Geocoding Data

Source:

- Local Gujarat location list in `src/config.py`
- Nominatim / OpenStreetMap geocoding

Used in:

- `app.py`
- `services/geocode_service.py`
- `src/inference.py`
- `src/validator.py`

Purpose:

- Converts village/place names into latitude and longitude
- Supplies district/block/village hints
- Supports reverse geocoding and fallback location logic

Why it matters:

- The model uses `lat` and `lon` as explicit features.
- Without geolocation, the project cannot align a place name with satellite, climate, and texture data sources.

### E. Generated Model-Ready Feature Dataset

Source:

- `data/training_data_full.csv`

Built from:

- SHC-derived SOC target values
- coordinates
- satellite-derived or proxy spectral features
- climate features
- texture features
- chemical features

Used in:

- `src/train.py`
- `src/inference.py` via `predict_soc_from_features(...)`

Why it matters:

- This is the actual machine learning training dataset.
- It is not just a copy of SHC data; it is a fused dataset assembled from multiple sources.

### F. Chroma Knowledge Base Data

Source:

- Text documents defined in `src/kb.py`
- Persisted to `data/kb/`

Used in:

- `src/kb.py`
- `services/soil_service.py`
- `mcp_app/tools.py`

Purpose:

- Semantic search and question answering for soil and crop guidance

Why it matters:

- This data does not train the SOC prediction model.
- It supports the Soil AI / agronomy assistant features in the project.

### G. Crop Photo Input Data

Source:

- User-uploaded crop images
- OpenRouter vision models

Used in:

- `src/Photo.py`
- photo diagnosis section in `app.py`

Purpose:

- Diagnose crop deficiencies, pest damage, or disease signs from images

Why it matters:

- This is an auxiliary AI feature.
- It is not part of the SOC prediction model, but it is part of the overall product.

### H. App Weather Data

Source:

- Runtime weather API integration configured in `app.py`

Used in:

- Dashboard weather panel
- irrigation and advisory context

Purpose:

- Displays real-world current weather context to the user
- enriches recommendation outputs

Why it matters:

- This is not a primary training data source for the SOC model.
- It supports advisory and dashboard experience.

### Clear Conclusion

So, beyond Soil Health Card data, this project also uses:

- Sentinel-2 satellite data
- NASA POWER climate data
- SoilGrids soil texture data
- geocoding and coordinate data
- a fused training dataset in `training_data_full.csv`
- ICAR/knowledge-base text data
- user image inputs for photo diagnosis
- live weather data for dashboard/advisory support

The most accurate summary is:

**SHC provides the target/reference agronomy base, while satellite, climate, texture, and geolocation data provide the predictive features used by the SOC model.**

## 8.2 `data/training_data_full.csv`

Observed details:

- Rows: `14504`
- Columns:
  - `level`
  - `location`
  - `district`
  - `block`
  - `lat`
  - `lon`
  - `ndvi`
  - `evi`
  - `ndwi`
  - `bsi`
  - `swir1`
  - `clay_pct`
  - `sand_pct`
  - `rainfall`
  - `temperature`
  - `fe_ratio`
  - `zn_ratio`
  - `salinity`
  - `soc`

Project usage:

- Main supervised training dataset for `src/train.py`
- Also supports inference directly from precomputed rows via `predict_soc_from_features(...)`

Interpretation:

- This appears to be the merged model-ready dataset derived from:
  - Gujarat SHC target data
  - Geolocation coordinates
  - Satellite/climate/texture/chemical features

## 8.3 `data/kb/`

Persistent Chroma knowledge base.

Purpose:

- Semantic retrieval of ICAR-style soil and crop guidance

## 8.4 `assets/report_img.webp`

Purpose:

- Background image for generated HTML/PDF-style reports

## 9. Detailed Code Architecture

## 9.1 Core Domain Layer

### `src/config.py`

Role:

- Central configuration and domain bootstrap

What it does:

- Loads block-level soil data from `Gujarat_Soil_Health_All_Levels.csv`
- Computes dynamic `BLOCK_DATA`
- Provides fuzzy district/block lookup
- Defines RF and XGB hyperparameters
- Builds the Gujarat `LOCATIONS` list with coordinates and target metadata
- Provides automatic date range helpers

Why it matters:

- Many other files depend on it directly
- It is the main configuration backbone of the project

### `src/inference.py`

Role:

- Main real-time SOC prediction engine

What it does:

- Loads trained models
- Calls Sentinel Hub
- Calls NASA POWER
- Calls SoilGrids
- Reverse geocodes if needed
- Pulls chemical features
- Applies fallbacks for missing data
- Builds the model feature vector
- Produces SOC + uncertainty + feature dictionary

Why it matters:

- This is the core production inference pipeline

### `src/train.py`

Role:

- Model training pipeline

What it does:

- Loads training CSV
- Applies block-level split
- Trains RF and XGB on log-transformed SOC
- Calculates ensemble weights
- Evaluates on test set
- Saves trained artifacts

Why it matters:

- This file creates the models needed by the app and MCP server

### `src/validator.py`

Role:

- Ground truth and lookup engine

What it does:

- Loads and preprocesses the Gujarat SHC CSV
- Computes village/block/district/state SOC
- Fuzzy-matches village/block/district names
- Supplies validation SOC
- Supplies block chemical features
- Supplies village dataframe for search

Why it matters:

- This file is the bridge between ML prediction and government reference data

### `src/reco.py`

Role:

- Agronomy recommendation engine

What it does:

- Soil score
- Crop suitability
- Fertilizer recommendation
- Carbon estimate
- Irrigation advice
- Sowing calendar
- Yield estimate
- Bundled `full_analysis(...)`

Why it matters:

- This is where the project turns SOC into farmer-facing recommendations

## 9.2 Data Creation / Acquisition Layer

### `src/Generate_training_data.py`

Role:

- Training dataset generation script

What it does:

- Builds model-ready rows for villages/blocks/districts
- Resolves coordinates
- Fetches climate
- Derives/creates spectral and texture signals
- Computes soil target values
- Writes training CSV
- Supports coordinate refresh mode

Why it matters:

- This file is the likely origin of `training_data_full.csv`

### `src/download.py`

Role:

- External data ingestion script for Gujarat soil health portal data

What it does:

- Talks to the government GraphQL-like endpoint
- Parses district/block/village nutrient records
- Builds structured rows from raw API results
- Appears to be part of upstream data collection

Why it matters:

- This is likely how the SHC-style source data was originally assembled/refreshed

## 9.3 Knowledge and AI Layer

### `src/kb.py`

Role:

- Knowledge base builder and semantic retrieval module

What it does:

- Defines ICAR-style domain text chunks
- Builds ChromaDB collection
- Uses `all-MiniLM-L6-v2` embeddings
- Answers soil questions by semantic search

Why it matters:

- Powers retrieval-based agronomy answers

### `src/Photo.py`

Role:

- Crop image diagnosis helper

What it does:

- Reads OpenRouter API key
- Builds English/Gujarati prompts
- Calls vision models
- Returns diagnosis text

Why it matters:

- Adds a multimodal AI feature beyond SOC prediction

### `src/Nutrients.py`

Role:

- Village nutrient deficiency lookup module

What it does:

- Loads village-level SHC rows
- Converts counts to deficiency percentages
- Returns nutrient profile for a village

Why it matters:

- Enhances the dashboard with richer nutrient interpretation

## 9.4 Service Layer

### `services/geocode_service.py`

Role:

- Shared geocoding utility for app/service use

What it does:

- Normalizes input
- Tries local Gujarat location lookup
- Falls back to Nominatim
- Supports district-aware parsing

Why it matters:

- Intended reusable geocoding layer outside `app.py`

### `services/soil_service.py`

Role:

- Shared business logic for the MCP server and future app refactors

What it does:

- `get_soil_data(...)`
- `get_recommendations(...)`
- `search_villages(...)`
- `answer_soil_question(...)`

Why it matters:

- Clean service abstraction over lower-level modules

## 9.5 MCP Layer

### `mcp_app/server.py`

Role:

- FastMCP server bootstrap

What it does:

- Instantiates MCP server
- Registers tools
- Starts the MCP runtime

### `mcp_app/tools.py`

Role:

- MCP tool registration

What it does:

- Exposes the service layer as tools:
  - `get_soil_data_tool`
  - `get_recommendations_tool`
  - `search_villages_tool`
  - `answer_soil_question_tool`

### `mcp.py`

Role:

- Legacy or transitional standalone MCP entrypoint

What it does:

- Imports `mcp_app.server.main`
- Also contains older inline MCP implementation and documentation text

Observation:

- This file appears duplicated/transitional and may need cleanup.

## 9.6 UI Modular Layer

The repo contains a modularized `ui/` package, even though `app.py` still contains a lot of inline UI logic.

### `ui/theme.py`

Role:

- Applies Streamlit theme and CSS styling

### `ui/components.py`

Role:

- Shared UI building blocks

Functions:

- Sidebar rendering
- Hero section
- Location input widgets

### `ui/results.py`

Role:

- Summary metrics/results header

### `ui/panels.py`

Role:

- Weather panel
- Satellite indices panel
- Chemical panel

### `ui/insights.py`

Role:

- Soil score display

### `ui/advisory.py`

Role:

- Crop and fertilizer recommendation section

### `ui/agronomy.py`

Role:

- Carbon and irrigation section

### `ui/dashboard.py`

Role:

- Extended result rendering, likely for dashboard composition

### `ui/reports.py`

Role:

- Modular report generation

What it does:

- Generates HTML report
- Generates PDF report
- Renders report download controls

Observation:

- `ui/reports.py` overlaps with report logic still present in `app.py`, which suggests an in-progress refactor.

### `ui/assistant.py`

Role:

- Soil AI question-answer section

## 9.7 Main App File

### `app.py`

Role:

- The largest integrated application file

Contains:

- Streamlit setup and theme
- Sidebar and hero
- Weather helpers
- Localized translation support
- Geocoding helpers
- Fuzzy district/block helpers
- Analysis flow
- Report generation
- Dashboard rendering
- Charts and maps
- Soil AI section
- Crop photo diagnosis UI

Interpretation:

- `app.py` is still a monolithic orchestration file.
- The `ui/` package indicates the project is being or has been partially refactored toward modular UI.

## 10. File-by-File Introduction

This section provides a practical introduction to every important file seen in the repository.

### Root Files

- `app.py`
  - Main Streamlit application and current orchestration hub.

- `README.md`
  - Project readme, but currently appears to contain unresolved merge-conflict text and duplicated content. It should not be treated as the single source of truth until cleaned.

- `requirements.txt`
  - Python dependency list for app, ML, geospatial, MCP, retrieval, and reporting.

- `mcp.py`
  - Transitional or legacy MCP entrypoint with overlapping logic.

- `claude_desktop_config.json`
  - Likely example local MCP client configuration.

- `amnex1-487305-e783b74cfb4f (1).json`
  - Likely credentials or service account style file; should be handled carefully.

- `ui.zip`
  - Archived UI-related asset or module snapshot.

- `Packages · TXT`, `notepade.txt`, `python`, `streamlit`, `cls`
  - Miscellaneous local/support artifacts; these do not appear to be core application modules.

### `src/`

- `src/config.py`
  - Dynamic config, block data, hyperparameters, locations list.

- `src/train.py`
  - RF + XGB ensemble training pipeline.

- `src/inference.py`
  - Production inference engine with API calls and fallbacks.

- `src/validator.py`
  - SHC CSV-based ground truth and chemical lookup engine.

- `src/reco.py`
  - Recommendation and agronomy logic.

- `src/Generate_training_data.py`
  - Dataset-building pipeline.

- `src/download.py`
  - Upstream data acquisition/parser script.

- `src/kb.py`
  - Knowledge base embedding and retrieval module.

- `src/Nutrients.py`
  - Village nutrient deficiency summary lookup.

- `src/Photo.py`
  - OpenRouter photo diagnosis helper.

### `services/`

- `services/__init__.py`
  - Re-exports common service helpers.

- `services/geocode_service.py`
  - Shared geocoding logic.

- `services/soil_service.py`
  - Shared soil data/recommendation/search/QA service layer.

### `mcp_app/`

- `mcp_app/__init__.py`
  - Package marker.

- `mcp_app/server.py`
  - MCP server bootstrap.

- `mcp_app/tools.py`
  - MCP tool registration.

### `ui/`

- `ui/__init__.py`
  - Package marker.

- `ui/theme.py`
  - Theme/CSS application.

- `ui/components.py`
  - Sidebar, hero, and location input widgets.

- `ui/results.py`
  - Top-level result summary metrics.

- `ui/panels.py`
  - Weather, satellite, and chemical panels.

- `ui/insights.py`
  - Soil score and soil insight section.

- `ui/advisory.py`
  - Crop and fertilizer recommendation section.

- `ui/agronomy.py`
  - Carbon and irrigation outputs.

- `ui/dashboard.py`
  - Extended dashboard layout/rendering.

- `ui/reports.py`
  - HTML/PDF report generation and download UI.

- `ui/assistant.py`
  - Soil AI assistant section.

### `data/`

- `data/training_data_full.csv`
  - Model-ready training dataset.

- `data/Gujarat_Soil_Health_All_Levels.csv`
  - Core government-style soil health dataset.

- `data/kb/`
  - Chroma persistent vector store for knowledge search.

### `assets/`

- `assets/report_img.webp`
  - Report background image/branding asset.

## 11. Libraries and Stack

From `requirements.txt`, the main stack is:

- **UI**
  - `streamlit`
  - `streamlit-folium`
  - `plotly`
  - `folium`

- **Data and ML**
  - `pandas`
  - `numpy`
  - `scikit-learn`
  - `xgboost`
  - `joblib`

- **Networking / integration**
  - `requests`
  - `geopy`

- **Geospatial / remote sensing support**
  - `rasterio`
  - `earthengine-api`

- **Reporting**
  - `fpdf`
  - `reportlab`

- **MCP / retrieval**
  - `mcp`
  - `chromadb`
  - `sentence-transformers`

## 12. What Happens in This Project Internally

If we summarize the internal mechanics in one sentence:

The project converts a Gujarat place name into a geospatial feature vector, runs a resilient SOC ensemble prediction pipeline, validates it against government soil data, and then transforms the result into a farmer-facing decision-support experience.

More specifically:

- Government SHC data provides the agronomic truth foundation.
- Dataset generation scripts turn those labels into a model-ready table.
- Training scripts create RF and XGB models.
- Inference code calls external APIs live and fills missing values with fallbacks.
- Recommendation logic translates prediction into farm actions.
- Streamlit makes the result usable for a human.
- MCP makes the same logic callable by AI clients.
- ChromaDB and OpenRouter add QA and vision features.

## 13. Important Observations and Project Health Notes

These are important repo observations from reading the project:

- `README.md` appears to contain unresolved merge conflict markers and duplicated sections.
- `app.py` is still very large and contains logic that overlaps with the modular `ui/` package.
- `ui/reports.py` and `app.py` both contain report-generation behavior, which suggests incomplete refactoring.
- `mcp.py` contains both new and old MCP styles, which suggests a transitional architecture.
- Several files mix product code with experimental or local helper artifacts.

These do not make the project unusable, but they are useful to know if someone plans to maintain or deploy it.

## 14. Final Summary

This project is a **full-stack SOC intelligence platform for Gujarat agriculture**.

Its core identity is:

- **Domain**: soil health and agronomy
- **Prediction target**: Soil Organic Carbon
- **Region**: Gujarat, India
- **Data foundation**: Gujarat Soil Health Card data
- **Feature sources**: Sentinel Hub, NASA POWER, SoilGrids, geocoding, SHC chemistry
- **Models**: Random Forest + XGBoost ensemble
- **Interfaces**: Streamlit dashboard and MCP server
- **Extended AI features**: semantic agronomy QA and crop photo diagnosis

If someone asks, “what happens in this project?”, the best answer is:

It predicts soil organic carbon for Gujarat locations using a resilient multi-source feature pipeline, validates the result against government soil data, and turns that result into recommendations, visual analytics, downloadable reports, and AI-assisted agronomy tools.

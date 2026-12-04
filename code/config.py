from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
INPUT_DIR = DATA_DIR / "input"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"

BUILDING_DIR = INPUT_DIR / "building_stock"
POPULATION_DIR = INPUT_DIR / "population"
LANDFILL_INPUT_DIR = INPUT_DIR / "landfill"
CENSUS_TRACT_INPUT_DIR = INPUT_DIR / "census_tract"
SHAPEFILE_DIR = INPUT_DIR / "shapefiles"
PARAMETER_DIR = INPUT_DIR / "parameters"

PROCESSED_NATIONAL_DIR = PROCESSED_DIR / "national"
PROCESSED_COUNTY_DIR = PROCESSED_DIR / "county"
PROCESSED_CT_DIR = PROCESSED_DIR / "census_tract"
PROCESSED_LANDFILL_DIR = PROCESSED_DIR / "landfill"

NATIONAL_RESULTS_DIR = RESULTS_DIR / "national"
COUNTY_RESULTS_DIR = RESULTS_DIR / "county"
CT_RESULTS_DIR = RESULTS_DIR / "census_tract"
LANDFILL_RESULTS_DIR = RESULTS_DIR / "landfill"
UNCERTAINTY_RESULTS_DIR = RESULTS_DIR / "uncertainty"

FIGURE_DIR = RESULTS_DIR / "figures"
NATIONAL_FIGURE_DIR = FIGURE_DIR / "national"
COUNTY_MAP_DIR = FIGURE_DIR / "county_maps"
LANDFILL_MAP_DIR = FIGURE_DIR / "landfill_maps"

CT_PFAS_DIR = CT_RESULTS_DIR / "annual_landfill_pfas_accumulation"
CT_PAINT_DIR = CT_RESULTS_DIR / "annual_discarded_paint_mass"

CT_POPULATION_DIR = CENSUS_TRACT_INPUT_DIR / "census_tract_population_2000_2060"
CT_CAPAREA_FILE = CENSUS_TRACT_INPUT_DIR / "County_W_CapArea.csv"

# Average waste mass per unit landfill surface area (t/ha).
# Lang et al. (2017), Table 4: 0.14 Tg/ha, with 1 Tg = 1e6 t.
LANDFILL_SA = 1.4e5

for folder in [
    PROCESSED_NATIONAL_DIR,
    PROCESSED_COUNTY_DIR,
    PROCESSED_CT_DIR,
    PROCESSED_LANDFILL_DIR,
    NATIONAL_RESULTS_DIR,
    COUNTY_RESULTS_DIR,
    CT_RESULTS_DIR,
    LANDFILL_RESULTS_DIR,
    UNCERTAINTY_RESULTS_DIR,
    NATIONAL_FIGURE_DIR,
    COUNTY_MAP_DIR,
    LANDFILL_MAP_DIR,
    CT_PFAS_DIR,
    CT_PAINT_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)
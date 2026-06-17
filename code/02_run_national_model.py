import sys
from pathlib import Path
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR))

from config import PROCESSED_NATIONAL_DIR, NATIONAL_RESULTS_DIR
from utils.model_functions import compute_pfas_predict


def main():
    National_pop = pd.read_csv(PROCESSED_NATIONAL_DIR / "national_population.csv", index_col="year")
    National_StockSum = pd.read_csv(PROCESSED_NATIONAL_DIR / "national_stock_sum.csv", index_col=0)
    National_DemSum = pd.read_csv(PROCESSED_NATIONAL_DIR / "national_demolition_sum.csv", index_col=0)

    params_scenarios = pd.read_csv(
        PROCESSED_NATIONAL_DIR / "pfas_parameters_processed.csv",
        index_col="parameter"
    )

    pfas_mean = compute_pfas_predict(
        "mean",
        params_scenarios=params_scenarios,
        National_pop=National_pop,
        National_StockSum=National_StockSum,
        National_DemSum=National_DemSum,
    )

    pfas_low = compute_pfas_predict(
        "low",
        params_scenarios=params_scenarios,
        National_pop=National_pop,
        National_StockSum=National_StockSum,
        National_DemSum=National_DemSum,
    )

    pfas_high = compute_pfas_predict(
        "high",
        params_scenarios=params_scenarios,
        National_pop=National_pop,
        National_StockSum=National_StockSum,
        National_DemSum=National_DemSum,
    )

    pfas_mean.to_csv(NATIONAL_RESULTS_DIR / "PFAS_predict_national_mean.csv", index=False)
    pfas_low.to_csv(NATIONAL_RESULTS_DIR / "PFAS_predict_national_low.csv", index=False)
    pfas_high.to_csv(NATIONAL_RESULTS_DIR / "PFAS_predict_national_high.csv", index=False)

    print("Saved national low, mean, and high results.")


if __name__ == "__main__":
    main()
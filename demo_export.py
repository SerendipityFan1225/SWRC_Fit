"""Export the public demo dataset to XLSX and CSV."""

from pathlib import Path
from core.data_io import load_swrc_data
from core.comparison import compare_models
from core.export import export_excel, export_csv


def main():
    root = Path(__file__).resolve().parent
    data = load_swrc_data(root / "data/examples/demo_import.csv",
                          "suction_mpa", "water_percent", suction_type="total",
                          suction_unit="MPa", water_content_kind="gravimetric_percent",
                          dry_density=1.5)
    comparison = compare_models(data, n_starts=12, random_seed=42, rank_by="AICc")
    output = root / "outputs/export_demo"
    excel = export_excel(comparison, output / "SWRC_results.xlsx", overwrite=True)
    csv_files = export_csv(comparison, output / "csv", overwrite=True)
    print(f"Models: {comparison.n_successful}/{comparison.n_models} successful")
    print(f"Excel: {excel}")
    print(f"CSV: {len(csv_files)} files in {output / 'csv'}")


if __name__ == "__main__":
    main()

"""Demonstrate saving, restoring and re-exporting one self-contained project."""

from pathlib import Path
from core.data_io import load_swrc_data
from core.comparison import compare_models
from core.export import export_excel
from core.plotting import PlotOptions, plot_swrc, save_figure
from core.project import save_project, load_project


def main():
    root = Path(__file__).resolve().parent
    d = load_swrc_data(root / "data/examples/demo_import.csv",
                       "suction_mpa", "water_percent", suction_type="total",
                       suction_unit="MPa", water_content_kind="gravimetric_percent",
                       dry_density=1.5)
    settings = {"vg4":{"theta_s":{"fixed":.45}}}
    c = compare_models(d, parameter_settings=settings)
    options = PlotOptions(language="en", suction_scale="symlog")
    path = save_project(c, root / "projects/demo_project.swrcproj",
                        name="SWRC demonstration", notes="Self-contained sample",
                        parameter_settings=settings, plot_options=options, overwrite=True)
    print(f"Saved project: {path}")
    restored = load_project(path)
    print(f"Restored: {restored.name}")
    print(f"Models: {restored.comparison.n_successful}/{restored.comparison.n_models} successful")
    print(f"Data points: {len(restored.data.theta)}")
    print(f"Fixed VG4 parameters: {restored.comparison.entries[0].result.fixed_parameters}")
    print(f"Ranking: {restored.comparison.ranking_metric}")
    output = root / "outputs/project_demo"
    export_excel(restored.comparison, output / "Restored_results.xlsx", overwrite=True)
    save_figure(plot_swrc(restored.comparison,restored.plot_options),output / "Restored_curve.png")
    print(f"Restored results exported to {output}")


if __name__ == "__main__":
    main()

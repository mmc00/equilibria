"""
Example of reading variables and equations from GDX.
"""

from pathlib import Path

from equilibria.babel.gdx.reader import (
    get_equations,
    get_variables,
    read_gdx,
    read_variable_values,
)


def main():
    fixtures_dir = Path(__file__).resolve().parents[2] / "data" / "gdx_tests" / "specimens" / "gdx_fixtures"
    gdx_file = fixtures_dir / "variables_equations_test.gdx"

    if not gdx_file.exists():
        print(f"File not found: {gdx_file}")
        return

    print("Reading file with variables and equations...")
    gdx_data = read_gdx(gdx_file)

    print("\nVariables:")
    variables = get_variables(gdx_data)
    for v in variables:
        print(f"  {v['name']}: dim={v['dimension']}, records={v['records']}")

    print("\nEquations:")
    equations = get_equations(gdx_data)
    for eq in equations:
        print(f"  {eq['name']}: dim={eq['dimension']}, records={eq['records']}")

    # Try to read values (may be empty if the format is complex)
    if variables:
        var_name = variables[0]["name"]
        print(f"\nTrying to read variable '{var_name}'...")
        try:
            values = read_variable_values(gdx_data, var_name)
            print(f"  Values read: {len(values)}")
            if values:
                for key, attrs in list(values.items())[:2]:
                    print(f"    {key}: level={attrs['level']}, marginal={attrs['marginal']}")
            else:
                print("  (Could not read values - complex format)")
        except Exception as e:
            print(f"  Error: {e}")


if __name__ == "__main__":
    main()

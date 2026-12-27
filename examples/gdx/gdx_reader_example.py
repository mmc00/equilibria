"""
Usage example of the GDX reader.

This script shows how to use the module equilibria.babel.gdx.reader
to read whole GDX files.
"""

from pathlib import Path

from equilibria.babel.gdx.reader import (
    get_equations,
    get_parameters,
    get_sets,
    get_symbol,
    get_variables,
    read_equation_values,
    read_gdx,
    read_parameter_values,
    read_set_elements,
    read_variable_values,
)


def main():
    """Example of reading a whole GDX file."""
    # Path to the test GDX file
    fixtures_dir = Path(__file__).resolve().parents[2] / "data" / "gdx_tests" / "specimens" / "simple"
    gdx_file = fixtures_dir / "simple_test.gdx"

    if not gdx_file.exists():
        print(f"File not found: {gdx_file}")
        print("Generate it with: cd data/gdx_tests/specimens/simple && gams simple.gms")
        return

    print("=" * 70)
    print("EXAMPLE: Full reading of a GDX file")
    print("=" * 70)
    print()

    # 1. Read the whole GDX file
    print("1. Reading GDX file...")
    gdx_data = read_gdx(gdx_file)
    print(f"   File: {gdx_data['filepath']}")
    print(f"   GDX version: {gdx_data['header']['version']}")
    print(f"   Platform: {gdx_data['header']['platform']}")
    print(f"   Producer: {gdx_data['header']['producer']}")
    print()

    # 2. List all symbols
    print("2. Symbols in the file:")
    print(f"   Total: {len(gdx_data['symbols'])} symbols")
    for sym in gdx_data["symbols"]:
        print(
            f"   - {sym['name']:15s} ({sym['type_name']:10s}) "
            f"dim={sym['dimension']}, records={sym['records']}"
        )
    print()

    # 3. List unique elements (UEL)
    print("3. Unique Element List (UEL):")
    elements = gdx_data["elements"]
    print(f"   Total elements: {len(elements)}")
    print(f"   Elements: {', '.join(elements[:10])}")
    if len(elements) > 10:
        print(f"   ... and {len(elements) - 10} more")
    print()

    # 4. Get sets
    print("4. Sets:")
    sets = get_sets(gdx_data)
    for s in sets:
        print(f"   - {s['name']}: {s['description']}")
        try:
            set_elements = read_set_elements(gdx_data, s["name"])
            print(f"     Elements: {set_elements[:5]}")
            if len(set_elements) > 5:
                print(f"     ... and {len(set_elements) - 5} more")
        except Exception as e:
            print(f"     Error reading elements: {e}")
    print()

    # 5. Get parameters
    print("5. Parameters:")
    params = get_parameters(gdx_data)
    for p in params:
        print(f"   - {p['name']}: {p['description']}")
        print(f"     Dimension: {p['dimension']}, Records: {p['records']}")
        try:
            values = read_parameter_values(gdx_data, p["name"])
            if values:
                print(f"     Values read: {len(values)}")
                # Show some sample values
                sample_items = list(values.items())[:3]
                for key, val in sample_items:
                    print(f"       {key} = {val}")
                if len(values) > 3:
                    print(f"       ... and {len(values) - 3} more")
            else:
                print("     (No values read)")
        except Exception as e:
            print(f"     Error reading values: {e}")
    print()

    # 6. Get variables
    print("6. Variables:")
    variables = get_variables(gdx_data)
    if variables:
        for v in variables:
            print(f"   - {v['name']}: {v['description']}")
            print(f"     Dimension: {v['dimension']}, Records: {v['records']}")
            try:
                values = read_variable_values(gdx_data, v["name"])
                if values:
                    print(f"     Values read: {len(values)}")
                    # Show a sample value with all its attributes
                    sample_items = list(values.items())[:2]
                    for key, attrs in sample_items:
                        print(f"       {key}:")
                        print(f"         level:    {attrs['level']}")
                        print(f"         marginal: {attrs['marginal']}")
                        print(f"         lower:    {attrs['lower']}")
                        print(f"         upper:    {attrs['upper']}")
                        print(f"         scale:    {attrs['scale']}")
                else:
                    print("     (No values read)")
            except Exception as e:
                print(f"     Error reading values: {e}")
    else:
        print("   (No variables in this file)")
    print()

    # 7. Get equations
    print("7. Equations:")
    equations = get_equations(gdx_data)
    if equations:
        for eq in equations:
            print(f"   - {eq['name']}: {eq['description']}")
            print(f"     Dimension: {eq['dimension']}, Records: {eq['records']}")
            try:
                values = read_equation_values(gdx_data, eq["name"])
                if values:
                    print(f"     Values read: {len(values)}")
                    sample_items = list(values.items())[:2]
                    for key, attrs in sample_items:
                        print(f"       {key}:")
                        print(f"         level:    {attrs['level']}")
                        print(f"         marginal: {attrs['marginal']}")
                else:
                    print("     (No values read)")
            except Exception as e:
                print(f"     Error reading values: {e}")
    else:
        print("   (No equations in this file)")
    print()

    # 8. Search for a specific symbol
    print("8. Search for a specific symbol:")
    symbol_name = "sam"
    symbol = get_symbol(gdx_data, symbol_name)
    if symbol:
        print(f"   Symbol found: {symbol_name}")
        print(f"   Type: {symbol['type_name']}")
        print(f"   Dimension: {symbol['dimension']}")
        print(f"   Records: {symbol['records']}")
        print(f"   Description: {symbol['description']}")
        if symbol["type_name"] == "parameter":
            values = read_parameter_values(gdx_data, symbol_name)
            print(f"   Values read: {len(values)}")
    else:
        print(f"   Symbol '{symbol_name}' not found")
    print()

    print("=" * 70)
    print("Full reading finished successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()

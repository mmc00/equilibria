#!/usr/bin/env python3
"""
Full demo of the GDX reader.

Shows every capability of the module equilibria.babel.gdx.reader.
"""

import sys
from pathlib import Path

from equilibria.babel.gdx.reader import (
    get_equations,
    get_parameters,
    get_sets,
    get_symbol,
    get_variables,
    read_gdx,
    read_parameter_values,
    read_set_elements,
    read_variable_values,
)


def print_header(text: str, char: str = "=") -> None:
    """Print a decorated header."""
    print(f"\n{char * 70}")
    print(text)
    print(f"{char * 70}")


def demo_basic_read(gdx_file: Path) -> dict:
    """Demo 1: Basic reading."""
    print_header("DEMO 1: Basic Reading of a GDX File")

    gdx_data = read_gdx(gdx_file)

    print(f"\n📄 File: {gdx_data['filepath']}")
    print(f"📊 GDX version: {gdx_data['header']['version']}")
    print(f"💻 Platform: {gdx_data['header']['platform']}")
    print(f"🏭 Producer: {gdx_data['header']['producer'][:60]}...")
    print(f"🔢 Total symbols: {len(gdx_data['symbols'])}")
    print(f"🔤 Total unique elements: {len(gdx_data['elements'])}")

    return gdx_data


def demo_symbol_listing(gdx_data: dict) -> None:
    """Demo 2: Symbol listing."""
    print_header("DEMO 2: Symbol Listing")

    print("\nAll symbols:")
    print(f"{'Name':<15} {'Type':<12} {'Dim':<5} {'Records':<8} {'Description'}")
    print("-" * 70)

    for sym in gdx_data["symbols"]:
        name = sym["name"][:14]
        type_name = sym["type_name"]
        dim = sym["dimension"]
        records = sym["records"]
        desc = sym["description"][:30]
        print(f"{name:<15} {type_name:<12} {dim:<5} {records:<8} {desc}")


def demo_filter_by_type(gdx_data: dict) -> None:
    """Demo 3: Filtering by type."""
    print_header("DEMO 3: Filtering Symbols by Type")

    # Sets
    sets = get_sets(gdx_data)
    print(f"\n📦 Sets ({len(sets)}):")
    for s in sets:
        print(f"  • {s['name']}: {s['description']}")

    # Parameters
    params = get_parameters(gdx_data)
    print(f"\n🔢 Parameters ({len(params)}):")
    for p in params:
        print(f"  • {p['name']}: dim={p['dimension']}, records={p['records']}")

    # Variables
    variables = get_variables(gdx_data)
    if variables:
        print(f"\n📈 Variables ({len(variables)}):")
        for v in variables:
            print(f"  • {v['name']}: dim={v['dimension']}, records={v['records']}")
    else:
        print("\n📈 Variables: (none)")

    # Equations
    equations = get_equations(gdx_data)
    if equations:
        print(f"\n⚖️  Equations ({len(equations)}):")
        for eq in equations:
            print(f"  • {eq['name']}: dim={eq['dimension']}, records={eq['records']}")
    else:
        print("\n⚖️  Equations: (none)")


def demo_uel(gdx_data: dict) -> None:
    """Demo 4: Unique Element List."""
    print_header("DEMO 4: Unique Element List (UEL)")

    elements = gdx_data["elements"]
    print(f"\nTotal elements: {len(elements)}")
    print("\nFirst 20 elements:")
    for i, elem in enumerate(elements[:20], 1):
        print(f"  {i:2d}. {elem}")

    if len(elements) > 20:
        print(f"  ... and {len(elements) - 20} more")


def demo_read_sets(gdx_data: dict) -> None:
    """Demo 5: Reading sets."""
    print_header("DEMO 5: Reading Set Elements")

    sets = get_sets(gdx_data)
    for s in sets:
        print(f"\n📦 Set '{s['name']}':")
        try:
            elements = read_set_elements(gdx_data, s["name"])
            print(f"  Elements: {len(elements)}")
            for elem in elements[:10]:
                print(f"    • {elem}")
            if len(elements) > 10:
                print(f"    ... and {len(elements) - 10} more")
        except Exception as e:
            print(f"  ⚠️  Error: {e}")


def demo_read_parameters(gdx_data: dict) -> None:
    """Demo 6: Reading parameter values."""
    print_header("DEMO 6: Reading Parameter Values")

    params = get_parameters(gdx_data)
    for p in params[:3]:  # Only the first 3
        print(f"\n🔢 Parameter '{p['name']}' (dim={p['dimension']}):")
        try:
            values = read_parameter_values(gdx_data, p["name"])
            print(f"  Values read: {len(values)} of {p['records']}")

            # Show some values
            items = list(values.items())[:5]
            for key, val in items:
                key_str = str(key).replace("(", "").replace(")", "").replace("'", "")
                print(f"    {p['name']}({key_str}) = {val:.6f}")

            if len(values) > 5:
                print(f"    ... and {len(values) - 5} more")

        except Exception as e:
            print(f"  ⚠️  Error: {e}")


def demo_read_variables(gdx_data: dict) -> None:
    """Demo 7: Reading variables."""
    print_header("DEMO 7: Reading Variable Values")

    variables = get_variables(gdx_data)
    if not variables:
        print("\n(No variables in this file)")
        return

    for v in variables[:2]:  # Only the first 2
        print(f"\n📈 Variable '{v['name']}' (dim={v['dimension']}):")
        try:
            values = read_variable_values(gdx_data, v["name"])
            if values:
                print(f"  Values read: {len(values)}")
                items = list(values.items())[:2]
                for key, attrs in items:
                    key_str = str(key).replace("(", "").replace(")", "").replace("'", "")
                    print(f"    {v['name']}({key_str}):")
                    print(f"      level:    {attrs['level']:>12.6f}")
                    print(f"      marginal: {attrs['marginal']:>12.6f}")
                    print(f"      lower:    {attrs['lower']:>12.6f}")
                    print(f"      upper:    {attrs['upper']:>12.6f}")
                    print(f"      scale:    {attrs['scale']:>12.6f}")
            else:
                print("  (Could not read values)")
        except Exception as e:
            print(f"  ⚠️  Error: {e}")


def demo_search_symbol(gdx_data: dict, symbol_name: str) -> None:
    """Demo 8: Search for a specific symbol."""
    print_header("DEMO 8: Search for a Specific Symbol")

    print(f"\n🔍 Searching for symbol '{symbol_name}'...")

    symbol = get_symbol(gdx_data, symbol_name)
    if symbol:
        print("✅ Symbol found!")
        print(f"\n  Name:        {symbol['name']}")
        print(f"  Type:        {symbol['type_name']}")
        print(f"  Type code:   {symbol['type']} (flag: {symbol['type_flag']:#x})")
        print(f"  Dimension:   {symbol['dimension']}")
        print(f"  Records:     {symbol['records']}")
        print(f"  Description: {symbol['description']}")

        # Try to read values
        if symbol["type_name"] == "parameter":
            try:
                values = read_parameter_values(gdx_data, symbol_name)
                print(f"\n  📊 Values: {len(values)} read")
            except Exception as e:
                print(f"\n  ⚠️  Could not read values: {e}")
    else:
        print(f"❌ Symbol '{symbol_name}' not found")


def main():
    """Main function."""
    # Pick the file to read
    fixtures_dir = Path(__file__).resolve().parents[2] / "data" / "gdx_tests" / "specimens" / "simple"
    gdx_file = fixtures_dir / "simple_test.gdx"

    if len(sys.argv) > 1:
        gdx_file = Path(sys.argv[1])

    if not gdx_file.exists():
        print(f"❌ Error: File not found: {gdx_file}")
        print("\nUsage:")
        print(f"  {sys.argv[0]} [file.gdx]")
        print(f"\nIf no file is given, this one is used: {fixtures_dir / 'simple_test.gdx'}")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("🚀 FULL DEMO OF THE GDX READER")
    print("=" * 70)
    print(f"\nFile to analyse: {gdx_file}")

    try:
        # Demo 1: Basic reading
        gdx_data = demo_basic_read(gdx_file)

        # Demo 2: Symbol listing
        demo_symbol_listing(gdx_data)

        # Demo 3: Filtering by type
        demo_filter_by_type(gdx_data)

        # Demo 4: UEL
        demo_uel(gdx_data)

        # Demo 5: Reading sets
        demo_read_sets(gdx_data)

        # Demo 6: Reading parameters
        demo_read_parameters(gdx_data)

        # Demo 7: Reading variables
        demo_read_variables(gdx_data)

        # Demo 8: Symbol search
        if len(gdx_data["symbols"]) > 0:
            search_name = gdx_data["symbols"][0]["name"]
            demo_search_symbol(gdx_data, search_name)

        print_header("✅ DEMO COMPLETED SUCCESSFULLY")

    except Exception as e:
        print(f"\n❌ Error during the demo: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

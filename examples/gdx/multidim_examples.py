"""
Practical example of reading multidimensional parameters from GDX.

This example shows how to read and use parameters with 3+ dimensions,
typical of CGE (Computable General Equilibrium) models.
"""

from pathlib import Path

from equilibria.babel.gdx.reader import read_gdx, read_parameter_values


def example_3d_parameter():
    """Example with a 3D parameter: trade flows by origin, destination and good."""
    print("="*60)
    print("Example 1: 3D Parameter - Trade Flows")
    print("="*60)

    # In a real CGE model, you could have:
    # PARAMETER TRADE(i,r,rp) "Trade flows from region r to rp for good i"

    gdx_file = Path("data/gdx_tests/specimens/multidim_test/multidim_test.gdx")
    if not gdx_file.exists():
        print("⚠️  Test file not found")
        print("Run: cd data/gdx_tests/specimens/multidim_test && gams generate_multidim_test.gms")
        return

    data = read_gdx(gdx_file)

    # Read sparse 3D parameter
    trade_flows = read_parameter_values(data, "p3d_sparse")

    print(f"\nTotal trade flows: {len(trade_flows)}")
    print("\nFlows by good:")

    # Group by the first dimension (good)
    by_good = {}
    for (good, origin, dest), value in trade_flows.items():
        if good not in by_good:
            by_good[good] = []
        by_good[good].append(((origin, dest), value))

    for good, flows in sorted(by_good.items()):
        print(f"\n  {good}:")
        for (origin, dest), value in sorted(flows):
            print(f"    {origin} → {dest}: {value:,.0f}")


def example_4d_parameter():
    """Example with a 4D parameter: IO table by sector, product, region, time."""
    print("\n" + "="*60)
    print("Example 2: 4D Parameter - Input-Output Table")
    print("="*60)

    gdx_file = Path("data/gdx_tests/specimens/multidim_test/multidim_test.gdx")
    if not gdx_file.exists():
        print("⚠️  Test file not found")
        return

    data = read_gdx(gdx_file)

    # Read sparse 4D parameter
    io_table = read_parameter_values(data, "p4d_sparse")

    print(f"\nTotal IO coefficients: {len(io_table)}")

    # Analyse by region
    by_region = {}
    for (region, sector, product, factor), value in io_table.items():
        if region not in by_region:
            by_region[region] = []
        by_region[region].append(((sector, product, factor), value))

    print("\nCoefficients by region:")
    for region, coeffs in sorted(by_region.items()):
        print(f"\n  {region}: {len(coeffs)} coefficients")
        for (sector, product, factor), value in sorted(coeffs)[:3]:  # Show the first 3
            print(f"    {sector}.{product}.{factor}: {value:,.0f}")
        if len(coeffs) > 3:
            print(f"    ... and {len(coeffs)-3} more")


def example_slicing():
    """Slicing example: extract sub-tables of multidimensional parameters."""
    print("\n" + "="*60)
    print("Example 3: Slicing Multidimensional Parameters")
    print("="*60)

    gdx_file = Path("data/gdx_tests/specimens/multidim_test/multidim_test.gdx")
    if not gdx_file.exists():
        print("⚠️  Test file not found")
        return

    data = read_gdx(gdx_file)
    io_table = read_parameter_values(data, "p4d_sparse")

    # Slice 1: Fix region = 'i1'
    print("\nSlice for region 'i1':")
    region_i1 = {
        (s, p, f): v
        for (r, s, p, f), v in io_table.items()
        if r == 'i1'
    }
    print(f"  {len(region_i1)} coefficients")
    for key, val in list(region_i1.items())[:3]:
        print(f"    {key}: {val}")

    # Slice 2: Fix sector = 'j1'
    print("\nSlice for sector 'j1':")
    sector_j1 = {
        (r, p, f): v
        for (r, s, p, f), v in io_table.items()
        if s == 'j1'
    }
    print(f"  {len(sector_j1)} coefficients")
    for key, val in list(sector_j1.items())[:3]:
        print(f"    {key}: {val}")

    # Slice 3: 2D matrix (region, factor) for sector='j1', product='k1'
    print("\n2D matrix for sector='j1', product='k1':")
    matrix_2d = {
        (r, f): v
        for (r, s, p, f), v in io_table.items()
        if s == 'j1' and p == 'k1'
    }
    if matrix_2d:
        print("  Region  Factor  Value")
        print("  " + "-"*30)
        for (r, f), v in sorted(matrix_2d.items()):
            print(f"  {r:6}  {f:6}  {v:,.0f}")
    else:
        print("  (empty)")


def example_aggregation():
    """Aggregation example: sum values over dimensions."""
    print("\n" + "="*60)
    print("Example 4: Parameter Aggregation")
    print("="*60)

    gdx_file = Path("data/gdx_tests/specimens/multidim_test/multidim_test.gdx")
    if not gdx_file.exists():
        print("⚠️  Test file not found")
        return

    data = read_gdx(gdx_file)
    io_table = read_parameter_values(data, "p4d_sparse")

    # Aggregation 1: Total by region
    print("\nTotal by region:")
    by_region = {}
    for (region, sector, product, factor), value in io_table.items():
        by_region[region] = by_region.get(region, 0) + value

    for region, total in sorted(by_region.items()):
        print(f"  {region}: {total:,.0f}")

    # Aggregation 2: Total by sector (summing over regions, products, factors)
    print("\nTotal by sector:")
    by_sector = {}
    for (region, sector, product, factor), value in io_table.items():
        by_sector[sector] = by_sector.get(sector, 0) + value

    for sector, total in sorted(by_sector.items()):
        print(f"  {sector}: {total:,.0f}")

    # Aggregation 3: region × factor matrix (summing over sector and product)
    print("\nRegion × factor matrix:")
    matrix = {}
    for (region, sector, product, factor), value in io_table.items():
        key = (region, factor)
        matrix[key] = matrix.get(key, 0) + value

    # Get unique regions and factors
    regions = sorted(set(r for r, f in matrix))
    factors = sorted(set(f for r, f in matrix))

    # Print header
    print(f"  {'':6}", end="")
    for f in factors:
        print(f"  {f:>8}", end="")
    print()
    print("  " + "-" * (8 + len(factors) * 10))

    # Print rows
    for r in regions:
        print(f"  {r:6}", end="")
        for f in factors:
            val = matrix.get((r, f), 0)
            print(f"  {val:8,.0f}", end="")
        print()


if __name__ == "__main__":
    example_3d_parameter()
    example_4d_parameter()
    example_slicing()
    example_aggregation()

    print("\n" + "="*60)
    print("✅ Examples completed")
    print("="*60)

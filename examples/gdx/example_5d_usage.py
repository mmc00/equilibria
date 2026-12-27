"""
Practical example of using 5D parameters in CGE models.

5D parameters are common in advanced CGE models that consider
several dimensions such as: sector, product, origin region, destination region, time.
"""

from pathlib import Path

from equilibria.babel.gdx.reader import read_gdx, read_parameter_values


def example_5d_trade_matrix():
    """
    Example: 5D trade matrix
    Dimensions: sector × product × origin_region × destination_region × year
    """
    print("="*70)
    print("Example: 5D Trade Matrix")
    print("="*70)
    print("\nIn a multi-region CGE model with time series, we could have:")
    print("PARAMETER TRADE(sector, product, region_from, region_to, year)")
    print("\nDimensions:")
    print("  1. Production sector (i)")
    print("  2. Traded product (j)")
    print("  3. Origin region (k)")
    print("  4. Destination region (m)")
    print("  5. Year/period (n)")

    gdx_file = Path("data/gdx_tests/specimens/5d_test/test_5d.gdx")
    if not gdx_file.exists():
        print("\n⚠️  Test file not found")
        return

    data = read_gdx(gdx_file)
    trade = read_parameter_values(data, "p5d_sparse")

    print(f"\n📊 Total trade flows: {len(trade)}")

    # Analyse by origin region
    print("\n🌎 Flows by origin region:")
    by_origin = {}
    for (sector, product, origin, dest, period), value in trade.items():
        if origin not in by_origin:
            by_origin[origin] = []
        by_origin[origin].append(((sector, product, dest, period), value))

    for origin, flows in sorted(by_origin.items()):
        print(f"\n  Region {origin}: {len(flows)} flows")
        for (s, p, d, t), v in sorted(flows)[:3]:
            print(f"    {s}.{p} → {d} ({t}): {v:,.0f}")
        if len(flows) > 3:
            print(f"    ... and {len(flows)-3} more")


def example_5d_io_coefficients():
    """
    Example: 5D Input-Output Coefficients
    Dimensions: buyer_sector × seller_sector × region × factor × time
    """
    print("\n" + "="*70)
    print("Example: 5D Input-Output Coefficients")
    print("="*70)
    print("\nMultidimensional IO table:")
    print("PARAMETER IO(buyer_sector, seller_sector, region, factor, period)")

    gdx_file = Path("data/gdx_tests/specimens/5d_test/test_5d.gdx")
    if not gdx_file.exists():
        print("\n⚠️  Test file not found")
        return

    data = read_gdx(gdx_file)
    io_table = read_parameter_values(data, "p5d_dense")

    print(f"\n📊 Total coefficients: {len(io_table)}")

    # Build a 2D matrix to display: sector × region (averaging the other dims)
    print("\n📈 Aggregated matrix (sector × region):")
    matrix = {}
    for (sector, product, region, factor, period), value in io_table.items():
        key = (sector, region)
        matrix[key] = matrix.get(key, 0) + value

    # Get the unique dimensions
    sectors = sorted(set(s for s, r in matrix))
    regions = sorted(set(r for s, r in matrix))

    # Print the header
    print(f"\n  {'Sector':>8}", end="")
    for r in regions:
        print(f"  {r:>10}", end="")
    print(f"  {'Total':>10}")
    print("  " + "-" * (12 + len(regions) * 12 + 12))

    # Print the rows
    for s in sectors:
        print(f"  {s:>8}", end="")
        row_total = 0
        for r in regions:
            val = matrix.get((s, r), 0)
            row_total += val
            print(f"  {val:>10,.0f}", end="")
        print(f"  {row_total:>10,.0f}")

    # Column totals
    print("  " + "-" * (12 + len(regions) * 12 + 12))
    print(f"  {'Total':>8}", end="")
    grand_total = 0
    for r in regions:
        col_total = sum(matrix.get((s, r), 0) for s in sectors)
        grand_total += col_total
        print(f"  {col_total:>10,.0f}", end="")
    print(f"  {grand_total:>10,.0f}")


def example_5d_advanced_slicing():
    """Advanced slicing operations in 5D."""
    print("\n" + "="*70)
    print("Example: Advanced Slicing in 5D")
    print("="*70)

    gdx_file = Path("data/gdx_tests/specimens/5d_test/test_5d.gdx")
    if not gdx_file.exists():
        print("\n⚠️  Test file not found")
        return

    data = read_gdx(gdx_file)
    full_data = read_parameter_values(data, "p5d_sparse")

    print(f"\n📊 Full dataset: {len(full_data)} data points")

    # Slice 1: Fix 2 dimensions (origin and destination region)
    print("\n🔍 Slice 1: Origin region='k2', destination region='m2'")
    slice1 = {
        (s, p, t): v
        for (s, p, o, d, t), v in full_data.items()
        if o == 'k2' and d == 'm2'
    }
    print(f"  Results: {len(slice1)} points")
    for key, val in list(slice1.items())[:5]:
        print(f"    {key}: {val:,.0f}")

    # Slice 2: Extract a time series (fix all but time)
    print("\n📅 Slice 2: Time series for sector='i1', product='j2', origin='k1', destination='m1'")
    time_series = {
        t: v
        for (s, p, o, d, t), v in full_data.items()
        if s == 'i1' and p == 'j2' and o == 'k1' and d == 'm1'
    }
    if time_series:
        print(f"  Periods found: {sorted(time_series.keys())}")
        for t, v in sorted(time_series.items()):
            print(f"    {t}: {v:,.0f}")
    else:
        print("  (no data for this combination)")

    # Slice 3: 2D matrix of any pair of dimensions
    print("\n📊 Slice 3: Matrix (sector × product) for origin='k2', destination='m2', period='n1'")
    matrix_2d = {
        (s, p): v
        for (s, p, o, d, t), v in full_data.items()
        if o == 'k2' and d == 'm2' and t == 'n1'
    }
    if matrix_2d:
        sectors = sorted(set(s for s, p in matrix_2d))
        products = sorted(set(p for s, p in matrix_2d))

        print(f"\n  {'':>8}", end="")
        for p in products:
            print(f"  {p:>8}", end="")
        print()
        print("  " + "-" * (10 + len(products) * 10))

        for s in sectors:
            print(f"  {s:>8}", end="")
            for p in products:
                val = matrix_2d.get((s, p), 0)
                if val > 0:
                    print(f"  {val:>8,.0f}", end="")
                else:
                    print(f"  {'—':>8}", end="")
            print()
    else:
        print("  (no data for this combination)")


def example_5d_aggregations():
    """Elaborate aggregations over several dimensions."""
    print("\n" + "="*70)
    print("Example: Multiple Aggregations in 5D")
    print("="*70)

    gdx_file = Path("data/gdx_tests/specimens/5d_test/test_5d.gdx")
    if not gdx_file.exists():
        print("\n⚠️  Test file not found")
        return

    data = read_gdx(gdx_file)
    full_data = read_parameter_values(data, "p5d_dense")

    print(f"\n📊 Dataset: {len(full_data)} values")

    # Aggregation 1: Reduce to 3D (sum over dims 4 and 5)
    print("\n📉 Aggregation 1: Reduce 5D → 3D (sum over m and n)")
    agg_3d = {}
    for (s, p, r, f, t), v in full_data.items():
        key = (s, p, r)
        agg_3d[key] = agg_3d.get(key, 0) + v
    print(f"  Result: {len(agg_3d)} combinations")
    for key, val in list(agg_3d.items())[:5]:
        print(f"    {key}: {val:,.0f}")

    # Aggregation 2: Reduce to 2D (different combinations)
    print("\n📉 Aggregation 2: Reduce 5D → 2D (sector × region)")
    agg_2d_sr = {}
    for (s, p, r, f, t), v in full_data.items():
        key = (s, r)
        agg_2d_sr[key] = agg_2d_sr.get(key, 0) + v

    sectors = sorted(set(s for s, r in agg_2d_sr))
    regions = sorted(set(r for s, r in agg_2d_sr))

    print(f"\n  {'Sector':>8}", end="")
    for r in regions:
        print(f"  {r:>8}", end="")
    print()
    print("  " + "-" * (10 + len(regions) * 10))

    for s in sectors:
        print(f"  {s:>8}", end="")
        for r in regions:
            val = agg_2d_sr.get((s, r), 0)
            print(f"  {val:>8,.0f}", end="")
        print()

    # Aggregation 3: Total by single dimension
    print("\n📊 Aggregation 3: Totals by each dimension")

    dimensions = [
        ("Sector", 0),
        ("Product", 1),
        ("Region", 2),
        ("Factor", 3),
        ("Period", 4),
    ]

    for dim_name, dim_idx in dimensions:
        totals = {}
        for key, v in full_data.items():
            dim_val = key[dim_idx]
            totals[dim_val] = totals.get(dim_val, 0) + v

        print(f"\n  {dim_name}:")
        for k, v in sorted(totals.items()):
            print(f"    {k}: {v:>10,.0f}")


if __name__ == "__main__":
    example_5d_trade_matrix()
    example_5d_io_coefficients()
    example_5d_advanced_slicing()
    example_5d_aggregations()

    print("\n" + "="*70)
    print("✅ All 5D examples completed")
    print("="*70)

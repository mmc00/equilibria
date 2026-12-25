"""A MIP with wrong data does not load, and the method that is asked for balances it
(MAR-330)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from equilibria.sam_tools import run_mip_to_sam
from equilibria.sam_tools.mip_loader import MIPData, load_mip_excel
from equilibria.sam_tools.mip_raw_excel import MIPRawSAM

SECTORS = ["agr", "ind", "ser"]
FINAL = ["HH", "GOV", "INV", "EXP"]


def raw_table() -> pd.DataFrame:
    """The sheet of ``run_mip_to_sam``: what each industry pays is what it sells."""
    rows = [
        [25, 10, 15, 27, 14, 10, 19],
        [25, 50, 30, 19, 9, 6, 11],
        [20, 20, 15, 24, 12, 9, 20],
        [40, 50, 40, 0, 0, 0, 0],
        [10, 20, 20, 0, 0, 0, 0],
    ]
    index = [*SECTORS, "Valor Agregado", "Importaciones"]
    return pd.DataFrame(rows, index=index, columns=SECTORS + FINAL, dtype=object)


def blocks_table() -> pd.DataFrame:
    """The sheet of ``load_mip_excel``: the imports of each product, and the total."""
    table = raw_table()
    imports = pd.DataFrame(0, [f"importaciones {s}" for s in SECTORS], table.columns)
    imports.iloc[0, :3] = [10, 20, 20]
    imports.iloc[1, 3] = 5
    value_added = table.iloc[[3]].set_axis(["Remuneraciones"])
    total = pd.DataFrame([[120, 150, 120, 0, 0, 0, 0]], ["X"], table.columns)
    return pd.concat([table.iloc[:3], imports, value_added, total]).astype(object)


def save(table: pd.DataFrame, folder: Path) -> Path:
    path = folder / "mip.xlsx"
    table.to_excel(path, sheet_name="MIP")
    return path


def quiet_raw(table: pd.DataFrame, folder: Path) -> MIPRawSAM:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return MIPRawSAM.from_mip_excel(save(table, folder))


def quiet_blocks(table: pd.DataFrame, folder: Path) -> MIPData:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return load_mip_excel(save(table, folder))


def test_a_good_mip_loads_without_a_warning(tmp_path: Path) -> None:
    assert quiet_raw(raw_table(), tmp_path).to_mip().X.tolist() == [120, 150, 120]
    mip = quiet_blocks(blocks_table(), tmp_path)
    assert mip.n_products == 3
    assert mip.va_components == ["Remuneraciones"]
    # The production has the imported inputs too.
    assert mip.X.tolist() == [120, 150, 120]
    assert mip.F_m.loc["ind", "HH"] == 5


@pytest.mark.parametrize("load", [quiet_raw, quiet_blocks])
def test_a_cell_with_text_is_an_error(load, tmp_path: Path) -> None:
    table = raw_table() if load is quiet_raw else blocks_table()
    table.loc["ind", "ser"] = "n.d."
    with pytest.raises(ValueError, match="ind <- ser is not a number: 'n.d.'"):
        load(table, tmp_path)


@pytest.mark.parametrize("load", [quiet_raw, quiet_blocks])
def test_columns_in_another_order_are_an_error(load, tmp_path: Path) -> None:
    table = raw_table() if load is quiet_raw else blocks_table()
    table = table[["ind", "agr", "ser", *FINAL]]
    with pytest.raises(ValueError, match="same accounts in the same order"):
        load(table, tmp_path)


@pytest.mark.parametrize("load", [quiet_raw, quiet_blocks])
def test_a_repeated_product_is_an_error(load, tmp_path: Path) -> None:
    table = raw_table() if load is quiet_raw else blocks_table()
    table = table.set_axis(["agr", "agr", *table.index[2:]])
    with pytest.raises(ValueError, match="the products repeat agr"):
        load(table, tmp_path)


def test_a_mip_that_does_not_balance_warns_with_the_name(tmp_path: Path) -> None:
    for load, table in (
        (MIPRawSAM.from_mip_excel, raw_table()),
        (load_mip_excel, blocks_table()),
    ):
        table.loc["ind", "HH"] = 29
        path = save(table, tmp_path)
        with pytest.warns(UserWarning, match=r"product ind: -10 short .* 150"):
            load(path)


def test_the_raw_sheet_must_be_read_whole(tmp_path: Path) -> None:
    table = raw_table()
    total = pd.DataFrame([table.iloc[:2].sum()], ["Total"])
    with pytest.raises(ValueError, match="a total, the value added or the imports"):
        quiet_raw(pd.concat([table.iloc[:2], total, table.iloc[2:]]), tmp_path)

    with pytest.raises(ValueError, match="'Stocks' is not of households"):
        quiet_raw(table.rename(columns={"INV": "Stocks"}), tmp_path)

    with pytest.raises(ValueError, match="Inventarios, INV are all investment"):
        quiet_raw(table.rename(columns={"GOV": "Inventarios"}), tmp_path)

    mining = table.rename(index={"ind": "Exploration"}, columns={"ind": "Exploration"})
    with pytest.raises(ValueError, match="'Exploration' would be read as final"):
        quiet_raw(mining, tmp_path)

    table.loc["Importaciones", "HH"] = 7
    with pytest.raises(ValueError, match="the row of imports has numbers"):
        quiet_raw(table, tmp_path)


def test_the_blocks_must_be_found(tmp_path: Path) -> None:
    table = blocks_table()
    with pytest.raises(ValueError, match="no row of value added"):
        quiet_blocks(table.drop(index=["Remuneraciones"]), tmp_path)
    with pytest.raises(ValueError, match="3 products and 2 rows between"):
        quiet_blocks(table.drop(index=["importaciones ser"]), tmp_path)
    table.loc["Remuneraciones", "GOV"] = 3
    with pytest.raises(ValueError, match="value added has numbers in the columns"):
        quiet_blocks(table, tmp_path)


def unbalanced_raw(folder: Path) -> Path:
    table = raw_table()
    table.loc["ind", "HH"] = 39
    table.loc["agr", "INV"] = -10
    return save(table, folder)


@pytest.mark.filterwarnings("ignore:.*does not balance")
@pytest.mark.parametrize("option", ["ras", "gras", "sut_ras"])
def test_the_option_balances_the_mip(option: str, tmp_path: Path) -> None:
    sam = MIPRawSAM.from_mip_excel(unbalanced_raw(tmp_path))
    first = sam.to_mip()
    done = sam.balance_mip(option)
    after = sam.to_mip()
    assert done.iterations > 0
    assert done.gap_before == pytest.approx(20)
    assert after.balance_gaps().abs().to_numpy().max() < 1e-6
    pd.testing.assert_series_equal(after.X, first.X)
    pd.testing.assert_frame_equal(after.VA, first.VA)
    pd.testing.assert_frame_equal(after.Z_m, first.Z_m)
    assert (np.sign(after.F_d) == np.sign(first.F_d)).all(axis=None)


@pytest.mark.filterwarnings("ignore:.*does not balance")
def test_the_option_changes_the_sam(tmp_path: Path) -> None:
    path = unbalanced_raw(tmp_path)
    runs = {
        option: run_mip_to_sam(path, balancing_method=option)
        for option in ("none", "gras", "sut_ras")
    }
    for option, run in runs.items():
        done = [s for s in run.steps if s["step"] == f"mip_balance_{option}"]
        assert len(done) == (option != "none")
        assert run.steps[-1]["balance"]["max_row_col_abs_diff"] < 1e-6
    tables = [run.sam.to_dataframe().to_numpy() for run in runs.values()]
    assert np.abs(tables[0] - tables[1]).max() > 0.1
    assert np.abs(tables[1] - tables[2]).max() > 0.1


@pytest.mark.filterwarnings("ignore:.*does not balance")
def test_what_an_option_cannot_do_is_an_error(tmp_path: Path) -> None:
    path = unbalanced_raw(tmp_path)
    with pytest.raises(ValueError, match="entropy does not keep a negative cell"):
        run_mip_to_sam(path, balancing_method="entropy")
    with pytest.raises(ValueError, match="unknown balancing method 'grass'"):
        MIPRawSAM.from_mip_excel(path).balance_mip("grass")


def test_a_balanced_mip_is_left_as_it_is(tmp_path: Path) -> None:
    path = save(raw_table(), tmp_path)
    first = run_mip_to_sam(path, balancing_method="none").sam.to_dataframe()
    for option in ("ras", "gras", "sut_ras", "entropy"):
        after = run_mip_to_sam(path, balancing_method=option).sam.to_dataframe()
        pd.testing.assert_frame_equal(after, first)


def test_product_tax_rates_say_that_they_do_nothing(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match="product_tax_rates is not used"):
        run_mip_to_sam(
            save(raw_table(), tmp_path), product_tax_rates={"effective_rate": 0.08}
        )

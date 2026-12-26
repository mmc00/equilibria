"""Data models for SAM workflow execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from equilibria.babel.sam import SAM
from equilibria.sam_tools.enums import SAMFormat


class SAMTable(BaseModel):
    """Table-level SAM object with source metadata and editable matrix access."""

    sam: SAM
    source_path: Path
    source_format: str
    raw_df: pd.DataFrame | None = None
    data_start_row: int | None = None
    data_start_col: int | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def row_keys(self) -> list[tuple[str, ...]]:
        return self.sam.row_keys

    @property
    def col_keys(self) -> list[tuple[str, ...]]:
        return self.sam.col_keys

    @property
    def matrix(self) -> np.ndarray:
        return self.sam.matrix

    @matrix.setter
    def matrix(self, value: np.ndarray) -> None:
        self.sam.update_matrix(value)

    def to_dataframe(self) -> pd.DataFrame:
        return self.sam.to_dataframe()


class SAMWorkflowConfig(BaseModel):
    """Resolved workflow config from YAML."""

    name: str
    country: str | None
    input_path: Path
    input_format: SAMFormat
    output_path: Path
    output_format: SAMFormat
    input_options: dict[str, Any] = Field(default_factory=dict)
    transforms: list[dict[str, Any]] = Field(default_factory=list)
    report_path: Path | None
    output_symbol: str

    model_config = ConfigDict(arbitrary_types_allowed=True)

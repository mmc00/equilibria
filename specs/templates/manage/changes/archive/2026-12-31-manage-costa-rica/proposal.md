# MANAGE for Costa Rica

## Why

The template was checked on Ghana only. GTAP 9 has every region, and upstream's program makes the base
of any of them.

## What changes

- `data/manage/cri_gtap9`: the bridge file and SAM of Costa Rica, GAMS's baseline and VAT policy to
  2030, and `run_country.sh`, which makes them for any region of GTAP 9.
- `load("cri_gtap9")`, and `load` on the file or folder of any region.
- On the family backend, a policy with `baseline=` walks to a year from the baseline's solution when
  last year's does not lead there. In Costa Rica the higher VAT stops the borrowing of the government,
  and the fall of 2020 brings it back.

The calibration still comes from GAMS's run; reading the bridge file in Python is not part of this.

## Issues

MAR-266.

## Impact (areas, ADRs)

`templates/manage`, the door, the wheel (+3 MB). ADR-0010, ADR-0011.

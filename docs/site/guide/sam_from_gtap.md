# A SAM from a GTAP database

`sam_from_gtap` makes the social accounting matrix of one region from a GTAP database. It
does not depend on a model: the result is a `SAM`, as the one of any other source.

```python
from equilibria.sam_tools import sam_from_gtap

# A database of 3 regions that ships with the repository; use your own basedata.har.
sam = sam_from_gtap("data/gtap7/gtap7_3x3/basedata.har", region="USA")

sam.get_value("HHD", "household", "FAC", "Capital")  # millions of dollars
sam.check_balance()
sam.to_excel("sam_usa.xlsx")
```

For several regions, read the file once:

```python
from equilibria.sam_tools import GTAPDatabase, sam_from_gtap

database = GTAPDatabase("data/gtap7/gtap7_3x3/basedata.har")
sams = {region: sam_from_gtap(database, region) for region in database.regions}
```

## Which databases it reads

| Database | Names in the file | File |
|---|---|---|
| GTAP 7 model, GTAP 11 | `VDFB`, `VMFB`, `EVFB`, `MAKB`... | HAR or GDX |
| Classic, up to GTAP 10 | `VDFM`, `VIFM`, `VFM`, `TVOM`... | HAR or GDX |

The function finds out which one it is. You need your own licence of GTAP for the recent
releases.

## The accounts

An account is a category and a name. As in every SAM of `equilibria`, the row receives and the
column pays.

| Category | Accounts | It pays |
|---|---|---|
| `ACT` | the activities | inputs, factors, factor taxes and output taxes |
| `COM` | the commodities | the activities that make it, imports (c.i.f.), and its taxes |
| `FAC` | the factors | the household |
| `TAX` | `sales`, `imports`, `exports`, `output`, `income`, and `factor NAME` | the government |
| `HHD`, `GOV` | `household`, `government` | purchases and saving; the household pays the income tax |
| `INV` | `investment` | investment goods |
| `ROW` | `world` | exports (f.o.b.), transport margins sold abroad, and foreign saving |

Buyers pay purchasers' prices. A subsidy is a negative tax.

**Saving is worked out.** GTAP has one saving for the whole region and does not say who saves.
Here the household saves what it does not spend, and the government saves the taxes it does
not spend. Both together are the saving of the database plus depreciation. GTAP has no
transfers between them, so one of the two can be negative; a model with transfers has to add
them.

## Does it balance?

A GTAP database balances, so its SAM does too, and nothing is adjusted or dropped. In the
tests, every region of the fourteen databases of the repository balances to
four parts in a million.

If an account does not balance by more than 0.01 %, a warning names it. It happens with the
free GDX of GTAP 9 that comes with MANAGE-WB: its land was moved from one farm activity to the
others, so those activities have gaps that add up to zero. Such a SAM needs a balancing method
before a model uses it (see {doc}`mip_to_sam`), and GRAS cannot balance all of them: with Costa
Rica it stops and names raw milk and sugar cane.

That file also splits the land among agro-ecological zones. `land_zones=True` gives a factor
for each zone in the place of the land.

## Checked against

The program of the World Bank that makes the SAM of MANAGE-WB (`gtapSamV6.gms`), stopped before
its own changes, for Ghana and Costa Rica. Every cell is equal, with two exceptions:

- what the program had already cleaned: inputs under 0.01 % of the purchases of the buyer,
  activities under 3 million dollars, and a minimum of capital in each activity;
- the income tax on land, which the program leaves out when it splits the land among zones
  (102 million dollars in Ghana, 54 in Costa Rica).
